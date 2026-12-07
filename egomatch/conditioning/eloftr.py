"""Zero-retraining ego conditioning of EfficientLoFTR (CVPR 2024).

EfficientLoFTR finds coarse matches on a 1/8 grid with a dual-softmax over the full similarity matrix
(``CoarseMatching``). We add the ego bias to that matrix before the softmax, so the coarse search is told
where to look, and leave everything else (features, fine refinement) untouched:

    matcher = make_ego_conditioned(EfficientLoFTR)
    data = {"image0": ..., "image1": ..., "ego_bias": prior.bias(pts_a, pts_b)}
    matcher(data)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..conditioning import grid_points

INF = float("inf")


def build_coarse_bias(prior, hw0_c, hw1_c, stride: int, max_bias: float = 16.0) -> torch.Tensor:
    """(B, L, S) bias for the coarse grids (h0, w0) = ``hw0_c`` of image A and (h1, w1) = ``hw1_c`` of image B.
    ``prior`` must already be expressed in the pixel units of the images fed to the matcher.  The same bias as
    ``EgoPrior.bias`` on the cell centers: the anisotropic epipolar form when the prior carries a fundamental matrix,
    the isotropic kernel otherwise, gated per pair and per query cell."""
    from ..conditioning import epipolar_parallax_bias, grid_points, kernel_bias
    pts_a = grid_points(hw0_c[0], hw0_c[1], stride, prior.flow.device)[None].expand(prior.flow.shape[0], -1, -1)
    pts_b = grid_points(hw1_c[0], hw1_c[1], stride, prior.flow.device)[None].expand(prior.flow.shape[0], -1, -1)
    target, sigma_iso = prior.target_and_sigma(pts_a)
    gate = prior.point_gate(pts_a)
    if prior.Fmat is not None:
        sigma_perp = prior._sample_sigma(prior.log_var_perp, pts_a, sigma_iso)
        sigma_para = torch.maximum(sigma_perp, prior._sample_sigma(prior.log_var_para, pts_a, sigma_iso * 2.0))
        return epipolar_parallax_bias(pts_a, target, pts_b, prior.Fmat, sigma_perp, sigma_para, gate, max_bias)
    return kernel_bias(pts_a, target, pts_b, sigma_iso, gate, max_bias=max_bias)


class EgoCoarseMatching:
    """Factory: subclass the matcher's own ``CoarseMatching`` and override only ``forward`` -- identical
    computation, plus ``data['ego_bias']`` added to the similarity matrix when present."""

    def __new__(cls, original, max_bias: float = 16.0):
        from src.loftr.utils.coarse_matching import CoarseMatching

        class Conditioned(CoarseMatching):
            def __init__(self):
                super().__init__(original.config)
                self.max_bias = max_bias
                self.load_state_dict(original.state_dict())

            def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
                feat_c0, feat_c1 = (feat / feat.shape[-1] ** 0.5 for feat in (feat_c0, feat_c1))
                if self.fp16matmul:
                    sim = torch.einsum("nlc,nsc->nls", feat_c0, feat_c1) / self.temperature
                    if mask_c0 is not None:
                        sim = sim.masked_fill(~(mask_c0[..., None] * mask_c1[:, None]).bool(), -1e4)
                else:
                    with torch.autocast(enabled=False, device_type="cuda"):
                        sim = (torch.einsum("nlc,nsc->nls", feat_c0, feat_c1) / self.temperature).float()
                        if mask_c0 is not None:
                            sim = sim.masked_fill(~(mask_c0[..., None] * mask_c1[:, None]).bool(), -INF)
                del feat_c0, feat_c1
                if data.get("ego_bias", None) is not None:
                    sim = sim + data["ego_bias"].to(sim.dtype)
                if not self.skip_softmax:
                    sim = F.softmax(sim, 1) * F.softmax(sim, 2)
                data.update({"conf_matrix": sim})
                data.update(**self.get_coarse_match(sim, data))

        conditioned = Conditioned()
        conditioned.load_state_dict(original.state_dict())
        conditioned.train(original.training)
        return conditioned


def make_ego_conditioned(matcher, max_bias: float = 16.0):
    """Attach the ego-conditioned coarse matching to an EfficientLoFTR (in place) and return it.
    Needs `` EfficientLoFTR `` on ``sys.path`` (its ``src`` package provides ``CoarseMatching``)."""
    matcher.coarse_matching = EgoCoarseMatching(matcher.coarse_matching, max_bias)
    return matcher


def run(matcher, image0: torch.Tensor, image1: torch.Tensor, prior, max_bias: float = 16.0) -> dict:
    """Run a conditioned matcher. ``prior`` is an ``EgoPrior`` in the pixel units of ``image0``/``image1``."""
    hw0_c = (image0.shape[2] // 8, image0.shape[3] // 8)
    hw1_c = (image1.shape[2] // 8, image1.shape[3] // 8)
    data = {"image0": image0, "image1": image1,
            "ego_bias": build_coarse_bias(prior, hw0_c, hw1_c, matcher.config["resolution"][0], max_bias)}
    with torch.inference_mode():
        matcher(data)
    return {k: data[k] for k in ("mkpts0_f", "mkpts1_f", "mconf") if k in data}
