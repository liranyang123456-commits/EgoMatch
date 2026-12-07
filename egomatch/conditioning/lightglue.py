"""Zero-retraining ego conditioning of LightGlue (ICCV 2023).

LightGlue alternates self- and cross-attention between the two keypoint sets; every cross-attention layer turns the
query / key similarity into a softmax over the keypoints of the other image.  The ego prior enters there, as an
additive bias on those logits (the same ``EgoPrior.bias`` the coarse matcher of EfficientLoFTR gets):

    matcher = make_ego_conditioned(LightGlue(features="superpoint", width_confidence=-1))
    matches = run(matcher, feats0, feats1, prior)

Nothing is resampled and no weight changes.  Point pruning has to be off: it drops keypoints between layers, which
would require re-indexing the bias; early exit stays on (a confident, biased model may stop earlier).
"""
from __future__ import annotations

from contextvars import ContextVar

import torch
import torch.nn.functional as F

_CONTEXT = ContextVar("egomatch_lightglue_bias", default=None)


def ego_bias(pts_a: torch.Tensor, pts_b: torch.Tensor, prior, max_bias: float = 16.0) -> torch.Tensor:
    """(B, 1, M, N) bias for the cross-attention logits (shared by all heads; ``pts`` in the pixels of ``prior``)."""
    return prior.bias(pts_a, pts_b, max_bias)[:, None].to(torch.float32)


class ConditionedCrossBlock:
    """Factory: subclass the matcher's own ``CrossBlock`` and override only ``forward`` -- the same computation,
    plus the ego bias of the current context on the similarity before both softmaxes."""

    def __new__(cls, original):
        from lightglue.lightglue import CrossBlock

        class Conditioned(CrossBlock):
            def forward(self, x0, x1, mask=None):
                bias = _CONTEXT.get()
                if bias is None:
                    return super().forward(x0, x1, mask)
                qk0, qk1 = self.map_(self.to_qk, x0, x1)
                v0, v1 = self.map_(self.to_v, x0, x1)
                qk0, qk1, v0, v1 = [t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (qk0, qk1, v0, v1)]
                sim = torch.einsum("bhid,bhjd->bhij", qk0, qk1) * self.scale + bias.to(qk0.dtype)
                if mask is not None:
                    sim = sim.masked_fill(~mask, -float("inf"))
                attn01 = F.softmax(sim, dim=-1)
                attn10 = F.softmax(sim.transpose(-1, -2).contiguous(), dim=-1)
                m0 = torch.einsum("bhij,bhjd->bhid", attn01, v1)
                m1 = torch.einsum("bhji,bhjd->bhid", attn10.transpose(-2, -1), v0)
                if mask is not None:
                    m0, m1 = m0.nan_to_num(), m1.nan_to_num()
                m0, m1 = self.map_(lambda t: t.transpose(1, 2).flatten(start_dim=-2), m0, m1)
                m0, m1 = self.map_(self.to_out, m0, m1)
                x0 = x0 + self.ffn(torch.cat([x0, m0], -1))
                x1 = x1 + self.ffn(torch.cat([x1, m1], -1))
                return x0, x1

        conditioned = Conditioned.__new__(Conditioned)
        conditioned.__dict__ = original.__dict__.copy()
        return conditioned


def make_ego_conditioned(matcher):
    """Wrap every cross-attention block of a LightGlue (in place) and return it.  The matcher must have been built
    with ``width_confidence=-1`` (no point pruning).  Needs the ``lightglue`` package importable."""
    if getattr(matcher.conf, "width_confidence", -1) > 0:
        raise ValueError("build the LightGlue with width_confidence=-1: point pruning would invalidate the bias indices")
    for layer in matcher.transformers:
        layer.cross_attn = ConditionedCrossBlock(layer.cross_attn)
    return matcher


def run(matcher, feats0: dict, feats1: dict, prior, max_bias: float = 16.0) -> dict:
    """Run a conditioned LightGlue on the feature dicts of the two images (keypoints in the pixels of ``prior``)."""
    bias = ego_bias(feats0["keypoints"], feats1["keypoints"], prior, max_bias)
    token = _CONTEXT.set(bias)
    try:
        with torch.inference_mode():
            out = matcher({"image0": feats0, "image1": feats1})
    finally:
        _CONTEXT.reset(token)
    return out
