"""Training-free in-plane roll ("roll anchor") of EgoMatch.

Large in-plane rotation is the number-one failure mode of keypoint detectors and learned matchers, and it is
the one ego-motion component that can be estimated *without any learning and without depth*: camera roll about
the optical axis rotates the image about the principal point, so in a polar grid centred there it is a pure 1-D
circular shift of the angle axis.

Orientation-channel features (soft gradient-orientation histograms, HOG-like) are rotation-covariant by
construction: rotating the image by theta shifts the polar angle axis by theta *and* cyclically shifts the
orientation channels by theta.  The anchor therefore scores every roll hypothesis k by

    score(k) = sum_{rho, phi, c}  A(rho, phi, c) * B(rho, phi + k, c + k * C / N_phi)

and reports the circular mode, its concentration and a peak-to-sidelobe ratio (PSR).  No parameters are
trained; the decoupler uses the anchor to de-roll image B for its own encoders and Module 2 uses it to de-roll
the image for orientation-sensitive sparse detectors (SuperPoint / XFeat), mapping keypoints back exactly.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import geometry as G


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur (radius 3 sigma) with replicated borders, per channel."""
    radius = max(1, int(3 * sigma))
    k = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    g = torch.exp(-0.5 * (k / sigma) ** 2)
    g = (g / g.sum())
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), g.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), g.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)


def orientation_histogram(image: torch.Tensor, bins: int = 8, stride: int = 8, sigma: float = 3.0) -> torch.Tensor:
    """Soft gradient-orientation histogram of an RGB image in [0, 1] (B, 3, H, W) -> unit vectors (B, bins, h, w).

    Each entry pools the gradient energy per orientation (undirected, period pi) over an *isotropic* Gaussian
    window (sigma pixels) centred at pixel ``i * stride + stride / 2`` of every axis, then is L2-normalized over
    the channels. Circular pooling is what makes the histogram rotation-covariant: square average-pooling cells
    do not rotate with the image and destroyed the correlation at 90 degrees.
    """
    gray = (0.299 * image[:, 0] + 0.587 * image[:, 1] + 0.114 * image[:, 2])[:, None].to(torch.float32)
    kx = gray.new_tensor([-1.0, 0.0, 1.0]).view(1, 1, 1, 3)                # horizontal derivative, (1, 1, 1, 3)
    padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(padded, kx)[..., 1:-1, :]                                 # crop back to the image size
    gy = F.conv2d(padded, kx.transpose(2, 3))[..., :, 1:-1]
    magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
    theta = torch.atan2(gy, gx)                                               # (-pi, pi]
    centers = torch.arange(bins, device=image.device, dtype=torch.float32) * (math.pi / bins)
    # relu(cos(2 (theta - c)))^(bins/2) is a soft, non-negative vote for orientation c (period pi in theta).
    votes = F.relu(torch.cos(2.0 * (theta - centers[None, :, None, None]))).pow(bins // 2) * magnitude
    hist = _gaussian_blur(votes, sigma)[:, :, stride // 2::stride, stride // 2::stride]
    return F.normalize(hist, dim=1, eps=1e-8)


class RotaryAnchor(nn.Module):
    """Parameter-free roll estimator (see module docstring)."""

    def __init__(self, bins: int = 8, n_phi: int = 72, n_rho: int = 16, stride: int = 8, sigma: float = 3.0,
                 rho_lo: float = 0.25, conf_lo: float = 2.0, conf_hi: float = 6.0):
        super().__init__()
        assert n_phi % bins == 0, "n_phi must be a multiple of bins so that orientation shifts align"
        self.bins, self.n_phi, self.n_rho, self.stride, self.sigma, self.rho_lo = bins, n_phi, n_rho, stride, sigma, rho_lo
        self.conf_lo, self.conf_hi = conf_lo, conf_hi
        self.angles = None                                                     # cached (N,) hypothesis angles in degrees

    def _polar(self, feat: torch.Tensor, center: torch.Tensor, rho_max: torch.Tensor):
        """Sample (B, C, h, w) features on a polar grid -> (B, C, N_rho, N_phi)."""
        B, _, h, w = feat.shape
        H_img, W_img = h * self.stride, w * self.stride
        radii = torch.linspace(math.log(self.rho_lo), 0.0, self.n_rho, device=feat.device).exp()  # (N_rho,) in [rho_lo, 1]
        phis = torch.arange(self.n_phi, device=feat.device, dtype=torch.float32) * (2.0 * math.pi / self.n_phi)
        rr = radii[None, :, None] * rho_max[:, None, None]                     # (B, N_rho, 1)
        xs = center[:, 0, None, None] - 0.5 + rr * torch.cos(phis)[None, None, :]
        ys = center[:, 1, None, None] - 0.5 + rr * torch.sin(phis)[None, None, :]   # (B, N_rho, N_phi), full-res pixels
        # Lattice entry i sits at pixel i * stride + stride / 2, i.e. (i + 0.5) * stride - 0.5 shifted by half a
        # pixel (hence the -0.5 above); it is sampled with the normalized coordinates of the full-resolution image.
        gx = (2.0 * xs + 1.0) / W_img - 1.0
        gy = (2.0 * ys + 1.0) / H_img - 1.0
        grid = torch.stack([gx, gy], dim=-1).to(feat.dtype)
        return F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    @torch.no_grad()
    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor, K: torch.Tensor | None = None,
                center: torch.Tensor | None = None):
        """Estimate the in-plane roll of image B relative to image A.

        Args:
            image_a, image_b: RGB in [0, 1], (B, 3, H, W). K: (B, 3, 3) intrinsics (principal point = roll center);
                ``center`` (B, 2) overrides it (default: image center).
        Returns:
            dict with ``roll_deg`` (B,) in (-180, 180], ``confidence`` (B,) in [0, 1], ``psr`` (B,) peak-to-sidelobe
            ratio, ``concentration`` (B,), ``scores`` (B, N).
        """
        H_img, W_img = image_a.shape[-2:]
        if center is None:
            center = K[:, :2, 2].float() if K is not None else image_a.new_tensor([(W_img - 1) / 2.0, (H_img - 1) / 2.0])[None].expand(image_a.shape[0], -1)
        center = center.to(torch.float32)
        rho_max = 0.95 * torch.minimum(torch.minimum(center[:, 0], center[:, 1]),
                                       torch.minimum(W_img - 1.0 - center[:, 0], H_img - 1.0 - center[:, 1])).clamp_min(8.0)
        Pa = self._polar(orientation_histogram(image_a, self.bins, self.stride, self.sigma), center, rho_max)
        Pb = self._polar(orientation_histogram(image_b, self.bins, self.stride, self.sigma), center, rho_max)
        Pa, Pb = Pa.permute(0, 2, 3, 1), Pb.permute(0, 2, 3, 1)               # (B, N_rho, N_phi, C)
        C, N = self.bins, self.n_phi
        # Orientations are undirected (period 180 deg) while the polar angle has period 360 deg: a roll of
        # theta_k = k * 360 / N shifts the orientation channels by theta_k / 180 * C = k * 2C / N.
        shift = (torch.arange(N, device=image_a.device, dtype=torch.float32) * (2.0 * C / N)) % C
        c0 = shift.floor().long() % C
        frac = (shift - shift.floor())[:, None, None, None]
        scores = []
        for k in range(N):
            phi_shifted = torch.roll(Pb, shifts=-k, dims=2)                   # [..., m] = Pb[..., m + k]
            chan = (1.0 - frac[k]) * torch.roll(phi_shifted, shifts=-int(c0[k]), dims=3) \
                + frac[k] * torch.roll(phi_shifted, shifts=-int((c0[k] + 1) % C), dims=3)
            scores.append((Pa * chan).sum(dim=(1, 2, 3)))
        scores = torch.stack(scores, dim=1)                                   # (B, N)
        # Circular smoothing and peak statistics.
        kernel = torch.exp(-0.5 * (torch.arange(-3, 4, device=scores.device, dtype=torch.float32) / 1.0) ** 2)
        kernel = kernel / kernel.sum()
        padded = F.pad(scores[:, None, :], (3, 3), mode="circular")
        smooth = F.conv1d(padded, kernel[None, None]).squeeze(1)              # (B, N)
        peak = smooth.argmax(dim=1)
        peak_value = smooth.gather(1, peak[:, None]).squeeze(1)
        mean = smooth.mean(dim=1)
        std = smooth.std(dim=1).clamp_min(1e-8)
        psr = (peak_value - mean) / std
        # Circular soft-argmax around the mode (sub-bin precision), then the concentration of that distribution.
        angles = torch.arange(N, device=scores.device, dtype=torch.float32) * (360.0 / N)
        weights = torch.exp((smooth - peak_value[:, None]) / (0.5 * std[:, None]))
        weights = weights / weights.sum(dim=1, keepdim=True)
        rad = torch.deg2rad(angles)
        vec = torch.complex((weights * torch.cos(rad)).sum(1), (weights * torch.sin(rad)).sum(1))
        roll = torch.rad2deg(torch.angle(vec))                                # (-180, 180]
        confidence = torch.clamp((psr - self.conf_lo) / (self.conf_hi - self.conf_lo), 0.0, 1.0)
        return {"roll_deg": roll, "confidence": confidence, "psr": psr,
                "concentration": torch.abs(vec), "scores": smooth}

    @staticmethod
    def deroll_map(K: torch.Tensor, roll_deg: torch.Tensor) -> torch.Tensor:
        """Pixel-space homography F = K R_z(-roll) K^-1 that de-rolls image B: ``warp_image(image_b, F)`` is upright.
        A keypoint p' of the de-rolled image is at ``F^-1 p'`` in the original image."""
        return K.to(torch.float32) @ G.rot_z(-roll_deg) @ torch.linalg.inv(K.to(torch.float32))
