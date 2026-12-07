"""Module 3 of EgoMatch: Anisotropic Epipolar-Parallax Attention Bias and Sampson Rigidity Decoupling.

Given a predicted ego-motion prior from EpiHDec (Module 1):
  * Isotropic mode (legacy / planar fallback):
        bias[p_a, p_b] = -gate * 0.5 * ||p_b - q_ego(p_a)||^2 / sigma(p_a)^2
  * Anisotropic Epipolar-Parallax mode (matching-native default when F is provided):
    Decomposes the displacement into the component perpendicular to the epipolar line l_a = F [p_a; 1]
    (depth-independent, tightly constrained by sigma_perp) and the component parallel along the epipolar
    ray relative to the 1D parallax target q_ego(p_a) (constrained by sigma_para >= sigma_perp):
        bias[p_a, p_b] = -clip(gate * [ d_perp^2 / (2 sigma_perp^2) + d_para^2 / (2 sigma_para^2) ], 0, max_bias)
    When parallax/depth is uncertain (large sigma_para), this automatically relaxes into a razor-sharp
    epipolar-band prior that NEVER penalizes true matches along the epipolar line.

No RGB pixels are resampled, preserving sub-pixel sharpness. On the final correspondences, the same
Mahalanobis / Sampson consistency score combined with the decoupler's static mask yields the static
rigidity weight for dynamic outlier rejection.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def sample_flow(flow: torch.Tensor, pts: torch.Tensor, image_hw) -> torch.Tensor:
    """Bilinearly sample a flow (or scalar) field at pixel coordinates.

    Args:
        flow: (B, C, h, w) field aligned to an image of size ``image_hw`` = (H, W).
        pts: (B, N, 2) pixel coordinates in the same units.
    Returns:
        (B, N, C).
    """
    H, W = image_hw
    gx = (2.0 * pts[..., 0] + 1.0) / W - 1.0
    gy = (2.0 * pts[..., 1] + 1.0) / H - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(2).to(flow.dtype)          # (B, N, 1, 2)
    return F.grid_sample(flow, grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(-1).transpose(1, 2)


def resize_flow(flow: torch.Tensor, size_hw) -> torch.Tensor:
    """Resample a flow field to another image size, keeping it consistent with the new pixel units."""
    h, w = flow.shape[-2:]
    out = F.interpolate(flow, size=size_hw, mode="bilinear", align_corners=False)
    scale = out.new_tensor([size_hw[1] / w, size_hw[0] / h]).view(1, 2, 1, 1)
    return out * scale


def rescale_fundamental(Fmat: torch.Tensor, old_hw, new_hw) -> torch.Tensor:
    """Rescale a pixel-space Fundamental matrix when images are resized from ``old_hw`` to ``new_hw``."""
    sx, sy = new_hw[1] / old_hw[1], new_hw[0] / old_hw[0]
    S_inv = Fmat.new_tensor([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]])
    return S_inv.T @ Fmat @ S_inv


def grid_points(h: int, w: int, stride: int = 1, device=None) -> torch.Tensor:
    """(h*w, 2) pixel centers of an (h, w) grid of cells of size ``stride``."""
    x = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * stride
    y = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * stride
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack([xx, yy], dim=-1).flatten(0, 1)


def apply_gate(bias: torch.Tensor, gate: torch.Tensor | None) -> torch.Tensor:
    """Scale a (B, N, M) bias by ``gate``: one weight per batch (B,) or per query point (B, N), the product of both
    when a per-pair reliability and a per-point ``EgoPrior.known`` are given."""
    if gate is None:
        return bias
    gate = gate.to(bias.dtype)
    return bias * (gate[:, None, None] if gate.dim() == 1 else gate[:, :, None])


def kernel_bias(pts_a: torch.Tensor, target_a: torch.Tensor, pts_b: torch.Tensor, sigma_a: torch.Tensor,
                gate: torch.Tensor | None = None, max_bias: float = 16.0) -> torch.Tensor:
    """(B, N, M) isotropic additive attention-logit bias."""
    distance2 = (pts_b[:, None, :, :] - target_a[:, :, None, :]).square().sum(dim=-1)
    sigma2 = (sigma_a[..., None].to(distance2.dtype)).square().clamp_min(1e-6)
    bias = (-0.5 * distance2 / sigma2).clamp(min=-max_bias)
    return apply_gate(bias, gate)


def epipolar_parallax_bias(pts_a: torch.Tensor, target_a: torch.Tensor, pts_b: torch.Tensor,
                           Fmat: torch.Tensor, sigma_perp: torch.Tensor, sigma_para: torch.Tensor,
                           gate: torch.Tensor | None = None, max_bias: float = 16.0) -> torch.Tensor:
    """(B, N, M) anisotropic Mahalanobis attention-logit bias in the local epipolar frame (normal, tangent).

    When the epipolar line ``l_a = F [p_a; 1]`` is well-defined (``||l_a[:2]|| > 1e-6``), penalizes
    perpendicular epipolar deviation with ``sigma_perp`` (depth-free!) and parallel deviation along the ray
    relative to ``target_a`` with ``sigma_para``. Falls back cleanly to isotropic bias near the epipole or
    under degenerate pure rotation (where ``F -> 0``).
    """
    B, N, _ = pts_a.shape
    p_a_h = torch.cat([pts_a, torch.ones_like(pts_a[..., :1])], dim=-1).to(torch.float32)
    lines = torch.einsum("bij,bnj->bni", Fmat.to(torch.float32), p_a_h)      # (B, N, 3)
    norm_xy = (lines[..., 0].square() + lines[..., 1].square()).sqrt()       # (B, N)
    valid_line = (norm_xy > 1e-6).to(torch.float32)                          # (B, N)
    inv_norm = 1.0 / norm_xy.clamp_min(1e-6)
    # Unit normal n = (lx, ly) / ||l_xy|| and unit tangent t = (-ny, nx) along the epipolar line.
    nx, ny = lines[..., 0] * inv_norm, lines[..., 1] * inv_norm
    tx, ty = -ny, nx

    # Exact signed perpendicular distance from every candidate p_b to the epipolar line l_a.
    d_perp = (lines[..., 0:1] * pts_b[:, None, :, 0]
              + lines[..., 1:2] * pts_b[:, None, :, 1]
              + lines[..., 2:3]) * inv_norm[..., None]                       # (B, N, M)
    # Signed along-ray distance from target_a projected onto the epipolar tangent.
    diff = pts_b[:, None, :, :].to(torch.float32) - target_a[:, :, None, :].to(torch.float32)
    d_para = diff[..., 0] * tx[..., None] + diff[..., 1] * ty[..., None]     # (B, N, M)

    sp2 = sigma_perp.to(torch.float32).square().clamp_min(1e-6)[..., None]
    sl2 = sigma_para.to(torch.float32).square().clamp_min(1e-6)[..., None]
    aniso = 0.5 * (d_perp.square() / sp2 + d_para.square() / sl2)
    iso = 0.5 * diff.square().sum(dim=-1) / sp2
    energy = valid_line[..., None] * aniso + (1.0 - valid_line[..., None]) * iso
    bias = (-energy).clamp(min=-max_bias)
    return apply_gate(bias, gate).to(pts_a.dtype)


def static_weight(match_b: torch.Tensor, target_a: torch.Tensor, sigma_a: torch.Tensor) -> torch.Tensor:
    """(B, N) in [0, 1]: isotropic agreement of final matches with the ego warp."""
    distance2 = (match_b - target_a).square().sum(dim=-1)
    return torch.exp(-0.5 * distance2 / sigma_a.square().clamp_min(1e-6))


def epipolar_line_distance(pts_a: torch.Tensor, match_b: torch.Tensor, Fmat: torch.Tensor) -> torch.Tensor:
    """(B, N) signed perpendicular distance (pixels) of matches to the epipolar line of their query in image B:
    ``d = l . p_b / ||l_xy||`` with ``l = F [p_a; 1]``.  Exactly the quantity the anisotropic bias penalizes."""
    p0 = torch.cat([pts_a, torch.ones_like(pts_a[..., :1])], dim=-1).to(torch.float32)
    p1 = torch.cat([match_b, torch.ones_like(match_b[..., :1])], dim=-1).to(torch.float32)
    lines = torch.einsum("bij,bnj->bni", Fmat.to(torch.float32), p0)
    num = (lines * p1).sum(dim=-1)
    den = (lines[..., 0].square() + lines[..., 1].square()).sqrt().clamp_min(1e-8)
    return num / den


def sampson_rigidity_weight(pts_a: torch.Tensor, match_b: torch.Tensor, Fmat: torch.Tensor,
                            sigma_perp: torch.Tensor, static_prob: torch.Tensor | None = None) -> torch.Tensor:
    """(B, N) in [0, 1]: depth-free epipolar rigidity score (Gaussian of the epipolar-line distance, times the
    learned static mask when available).  Independently moving content violates the epipolar constraint."""
    dist2 = epipolar_line_distance(pts_a, match_b, Fmat).square()
    geom_rigid = torch.exp(-0.5 * dist2 / sigma_perp.to(torch.float32).square().clamp_min(1e-6))
    if static_prob is not None:
        return (geom_rigid * static_prob.to(geom_rigid.dtype)).to(pts_a.dtype)
    return geom_rigid.to(pts_a.dtype)


class EgoPrior:
    """Matching-native ego prior of a batch, ready to inject into any cross-attention / coarse matcher.

    Uses the anisotropic epipolar-parallax bias automatically when ``Fmat`` is provided, and falls back
    cleanly to the isotropic bias when only ``flow_ego`` is supplied (e.g., synthetic probes).
    """

    def __init__(self, flow_ego: torch.Tensor, log_variance: torch.Tensor | None, gate: torch.Tensor | None,
                 image_hw, min_sigma: float = 2.0, Fmat: torch.Tensor | None = None,
                 log_var_perp: torch.Tensor | None = None, log_var_para: torch.Tensor | None = None,
                 static_prob: torch.Tensor | None = None, known: torch.Tensor | None = None):
        self.flow = flow_ego                                                 # (B, 2, H, W)
        self.known = known.to(flow_ego) if known is not None else None      # (B, 1, H, W) in [0, 1]: where the prior asserts a target
        self.log_variance = log_variance.to(flow_ego) if log_variance is not None else None
        self.log_var_perp = log_var_perp.to(flow_ego) if log_var_perp is not None else None
        self.log_var_para = log_var_para.to(flow_ego) if log_var_para is not None else None
        self.Fmat = Fmat.to(flow_ego) if Fmat is not None else None
        self.static_prob = static_prob.to(flow_ego) if static_prob is not None else None
        self.gate = gate.to(flow_ego) if gate is not None else flow_ego.new_ones(flow_ego.shape[0])
        self.image_hw = tuple(image_hw)
        self.min_sigma = min_sigma

    def resized(self, image_hw) -> "EgoPrior":
        interp = lambda t: F.interpolate(t, size=image_hw, mode="bilinear", align_corners=False) if t is not None else None
        F_new = rescale_fundamental(self.Fmat, self.image_hw, image_hw) if self.Fmat is not None else None
        return EgoPrior(
            resize_flow(self.flow, image_hw), interp(self.log_variance), self.gate, image_hw, self.min_sigma,
            Fmat=F_new, log_var_perp=interp(self.log_var_perp), log_var_para=interp(self.log_var_para),
            static_prob=interp(self.static_prob), known=interp(self.known),
        )

    def _sample_sigma(self, log_var_map: torch.Tensor | None, pts: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
        if log_var_map is None:
            return fallback
        var = self.min_sigma ** 2 + sample_flow(log_var_map, pts, self.image_hw)[..., 0].clamp(-5.0, 8.0).exp()
        return torch.sqrt(var)

    def target_and_sigma(self, pts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Where ``pts`` (B, N, 2) should land in B, and the isotropic tolerance there (B, N)."""
        flow = sample_flow(self.flow, pts, self.image_hw)
        base = torch.full_like(flow[..., 0], self.min_sigma)
        return pts + flow, self._sample_sigma(self.log_variance, pts, base)

    def point_gate(self, pts: torch.Tensor) -> torch.Tensor | None:
        """(B,) or (B, N): the gate of ``bias`` for the query points ``pts`` -- the per-pair gate, times the per-point
        ``known`` map where there is one, so that the prior asserts nothing where it does not know (a hole of a
        ground-truth flow, a cell a decoupler marks as invisible)."""
        if self.known is None:
            return self.gate
        return self.gate[:, None] * sample_flow(self.known, pts, self.image_hw)[..., 0].clamp(0.0, 1.0)

    def bias(self, pts_a: torch.Tensor, pts_b: torch.Tensor, max_bias: float = 16.0) -> torch.Tensor:
        target, sigma_iso = self.target_and_sigma(pts_a)
        gate = self.point_gate(pts_a)
        if self.Fmat is not None:
            sigma_perp = self._sample_sigma(self.log_var_perp, pts_a, sigma_iso)
            sigma_para = torch.maximum(sigma_perp, self._sample_sigma(self.log_var_para, pts_a, sigma_iso * 2.0))
            return epipolar_parallax_bias(pts_a, target, pts_b, self.Fmat, sigma_perp, sigma_para, gate, max_bias)
        return kernel_bias(pts_a, target, pts_b, sigma_iso, gate, max_bias)

    def consistency(self, pts_a: torch.Tensor, match_b: torch.Tensor) -> torch.Tensor:
        target, sigma_iso = self.target_and_sigma(pts_a)
        sp = sample_flow(self.static_prob, pts_a, self.image_hw)[..., 0] if self.static_prob is not None else None
        if self.Fmat is not None:
            sigma_perp = self._sample_sigma(self.log_var_perp, pts_a, sigma_iso)
            return sampson_rigidity_weight(pts_a, match_b, self.Fmat, sigma_perp, sp)
        w = static_weight(match_b, target, sigma_iso)
        return w * sp if sp is not None else w
