"""EpiHDec: the matching-native ego-motion decoupler of EgoMatch (Module 1 + Module 2, 2026-12 redesign).

Design goal: estimate *what a feature extractor and a matcher need to know about the camera motion* on
wide-baseline, cross-domain, 0-360 deg roll pairs -- and nothing else.  Every stage therefore differs from a
video 3D-reconstruction / optical-flow model (EgoRecon-XL and the first EgoDec draft):

  1. Hybrid matching encoder.  A frozen (option partly fine-tuned) DINOv2 semantic stream supplies the
     cross-domain, view-point-tolerant "what is where" tokens; a light local CNN stem supplies sharp 1/4 and
     1/8 geometry.  The ViT is fed at ``16 * k`` pixels so its patch-14 token grid is identical to the 1/16 cell
     grid of the images (no resampling of tokens).
  2. 2D-RoPE global coarse matcher (1/16).  Self / cross attention with rotary position embeddings (relative
     positions only -> resolution and roll robust), cosine dual-softmax matching, plus one learnable *geometry
     query token* that reads the initial 5-DoF relative pose (R through a 6-D code, translation direction),
     the parallax range and the in-plane roll from the global context.
  3. Depth-free dual two-view geometry.  (a) dominant homography by Hartley-normalized LM; (b) essential /
     fundamental matrix by a multi-seed 5-DoF Sampson-error LM (R in SO(3), u on S^2) with cheirality sign
     fixing and a 5x5 covariance.  No monocular depth, no metric scale: the same code runs on SfM, RGB-D and
     simulation data.
  4. 1D epipolar-ray parallax sweep (1/8).  Instead of a 2D cost volume or a regressed flow, every cell of A
     is matched along its *epipolar ray*  q(rho) ~ H_inf p + rho e_b  (17 hypotheses: dominant-plane anchor +
     16 log-spaced parallax values).  This is the only search a matcher has to do once the pose is known.
     Outputs: rigid ego flow, anisotropic (perpendicular / along-ray) uncertainties, visibility, static
     rigidity, a small non-rigid residual, and feature-domain canonicalized descriptors (no RGB resampling).

All coordinates are full-resolution pixels, ``T_0to1 = [R | t]`` maps camera A to camera B.
"""
from __future__ import annotations

import math
import os.path as osp

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from . import geometry as G

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _cosine_at(desc_b: torch.Tensor, desc_a: torch.Tensor, grid: torch.Tensor, n_pos: int) -> torch.Tensor:
    """Cosine similarity between each of the ``N`` descriptors ``desc_a`` (B, C, N) and ``desc_b`` (B, C, h, w)
    sampled at ``n_pos`` positions per descriptor: ``grid`` (B, n_pos * N, 1, 2) in [-1, 1] (outside the image:
    zero).  Returns (B, n_pos, N).  The sampled descriptors are computed again in the backward pass (a checkpoint),
    not kept for it: at batch 64 the fine pass would otherwise hold 12 GB of them."""
    B = desc_a.shape[0]

    def cosine(db, da, g):
        sampled = F.grid_sample(db, g, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1)
        return (da[:, :, None] * sampled.view(B, -1, n_pos, da.shape[2])).sum(dim=1)

    return torch.utils.checkpoint.checkpoint(cosine, desc_b, desc_a, grid, use_reentrant=False)


def normalize_image(image: torch.Tensor) -> torch.Tensor:
    """RGB in [0, 1] -> ImageNet-normalized; accepts (3, H, W) or (B, 3, H, W)."""
    shape = [1, 3, 1, 1] if image.dim() == 4 else [3, 1, 1]
    mean = image.new_tensor(IMAGENET_MEAN).view(shape)
    std = image.new_tensor(IMAGENET_STD).view(shape)
    return (image - mean) / std


# ---------------------------------------------------------------------------
# 1. Hybrid matching encoder
# ---------------------------------------------------------------------------

class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        groups = 8 if out_ch % 8 == 0 else 4
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.skip = nn.Identity() if (in_ch == out_ch and stride == 1) else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class LocalCNNStem(nn.Module):
    """Local geometric descriptor stem: 64 ch at 1/4, 128 ch at 1/8, 192 ch at 1/16 (about 1.3 M parameters)."""

    def __init__(self):
        super().__init__()
        self.s2 = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 32), nn.GELU())
        self.s4 = nn.Sequential(_ResBlock(32, 64, stride=2), _ResBlock(64, 64))
        self.s8 = nn.Sequential(_ResBlock(64, 128, stride=2), _ResBlock(128, 128))
        self.s16 = nn.Sequential(_ResBlock(128, 192, stride=2), _ResBlock(192, 192))

    def forward(self, x: torch.Tensor):
        f2 = self.s2(x)
        f4 = self.s4(f2)
        f8 = self.s8(f4)
        return f4, f8, self.s16(f8)


DINO_MODELS = {
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", 384, "dinov2_vits14_pretrain.pth"),
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", 768, "dinov2_vitb14_pretrain.pth"),
    "dinov2_l": ("vit_large_patch14_dinov2.lvd142m", 1024, "dinov2_vitl14_pretrain.pth"),
}


def load_dinov2(arch: str, pretrained: bool = True, weights_dir: str | None = None) -> nn.Module:
    """timm DINOv2 ViT without heads.  Weights are loaded from ``weights_dir/<file>`` with ``weights_only=True``
    (download them once with ``cloud/00_bootstrap.sh``); fall back to timm's own pretrained config."""
    import timm
    name, _, filename = DINO_MODELS[arch]
    model = timm.create_model(name, pretrained=False, dynamic_img_size=True, num_classes=0)
    if not pretrained:
        return model
    path = None if weights_dir is None else osp.join(weights_dir, filename)
    if path is not None and torch.os.path.isfile(path):
        from timm.models.vision_transformer import _convert_dinov2
        state = torch.load(path, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(_convert_dinov2(state, model), strict=False)
        missing = [k for k in missing if not k.startswith(("head", "fc_norm", "head_drop"))]
        if missing or unexpected:
            raise RuntimeError(f"DINOv2 weight mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
    else:
        model.load_pretrained(pretrained_cfg_overlay={"architecture": name})
    return model


class HybridMatchingEncoder(nn.Module):
    """DINOv2 semantic tokens (aligned to the 1/16 grid) + local CNN descriptors.

    ``arch``: ``dinov2_s|dinov2_b|dinov2_l`` or ``none`` (local CNN only, ablation).  ``unfreeze_dino_blocks``
    last ViT blocks (and the final norm) are fine-tuned with a small learning rate; everything before runs
    under ``no_grad`` and detached, so its activations never occupy training memory.
    """

    def __init__(self, arch: str = "dinov2_b", pretrained: bool = True, unfreeze_dino_blocks: int = 2,
                 weights_dir: str | None = None):
        super().__init__()
        self.arch = arch
        self.local_stem = LocalCNNStem()
        self.use_dino = arch in DINO_MODELS
        if self.use_dino:
            self.dino = load_dinov2(arch, pretrained, weights_dir)
            for p in self.dino.parameters():
                p.requires_grad = False
            n_blocks = len(self.dino.blocks)
            self.frozen_blocks = max(0, n_blocks - max(0, unfreeze_dino_blocks))
            if unfreeze_dino_blocks > 0:
                for blk in self.dino.blocks[self.frozen_blocks:]:
                    for p in blk.parameters():
                        p.requires_grad = True
                for p in self.dino.norm.parameters():
                    p.requires_grad = True
            semantic_dim = DINO_MODELS[arch][1]
        elif arch == "none":
            self.frozen_blocks = 0
            semantic_dim = 0
        else:
            raise ValueError(f"unsupported arch {arch}; choose from {list(DINO_MODELS) + ['none']}")
        self.fuse16 = nn.Sequential(
            nn.Conv2d(192 + semantic_dim, 256, 1, bias=False), nn.GroupNorm(16, 256), nn.GELU())
        self.channels = (64, 128, 256)

    def _forward_dino(self, image: torch.Tensor, h16: int, w16: int) -> torch.Tensor:
        dino = self.dino
        x_in = F.interpolate(image, size=(h16 * 14, w16 * 14), mode="bilinear", align_corners=False)
        with torch.no_grad():                                   # frozen trunk: no graph, no stored activations
            x = dino.patch_embed(x_in)
            x = dino._pos_embed(x)
            x = dino.patch_drop(x)
            x = dino.norm_pre(x)
            for blk in dino.blocks[:self.frozen_blocks]:
                x = blk(x)
        x = x.detach()
        for blk in dino.blocks[self.frozen_blocks:]:
            x = blk(x)
        x = dino.norm(x)
        n_prefix = getattr(dino, "num_prefix_tokens", 1)
        return x[:, n_prefix:, :].transpose(1, 2).reshape(x.shape[0], -1, h16, w16)

    def forward_frame(self, image: torch.Tensor):
        f4, f8, f16_loc = self.local_stem(image)
        h16, w16 = f16_loc.shape[-2:]
        f16_sem = self._forward_dino(image, h16, w16).to(f16_loc.dtype) if self.use_dino else f16_loc[:, :0]
        return f4, f8, self.fuse16(torch.cat([f16_loc, f16_sem], dim=1))

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor):
        if image_a.shape == image_b.shape:
            outs = self.forward_frame(torch.cat([image_a, image_b], dim=0))
            return [tuple(t.chunk(2, dim=0)) for t in outs]
        return [tuple(pair) for pair in zip(self.forward_frame(image_a), self.forward_frame(image_b))]


# ---------------------------------------------------------------------------
# 2. 2D-RoPE global coarse matcher + geometry query token
# ---------------------------------------------------------------------------

def rope_2d_freqs(h: int, w: int, head_dim: int, device, dtype=torch.float32):
    """(1, 1, h*w, head_dim) cosine / sine tables of 2D rotary embeddings (x on the first half, y on the second)."""
    assert head_dim % 4 == 0, head_dim
    quarter = head_dim // 4
    inv_freq = torch.exp(torch.arange(0, quarter, device=device, dtype=torch.float32) * (-math.log(10000.0) / quarter))
    xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32) * math.pi
    ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32) * math.pi
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    ang = torch.cat([xx.flatten()[:, None] * inv_freq[None, :], xx.flatten()[:, None] * inv_freq[None, :],
                     yy.flatten()[:, None] * inv_freq[None, :], yy.flatten()[:, None] * inv_freq[None, :]], dim=-1)
    return ang.cos()[None, None].to(dtype), ang.sin()[None, None].to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 4
    x1, x2, y1, y2 = x.split(d, dim=-1)
    return torch.cat([-x2, x1, -y2, y1], dim=-1)


def apply_rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """2D rotary embedding on (B, heads, L, head_dim) tokens."""
    return x * cos + _rotate_half(x) * sin


class RoPEAttention(nn.Module):
    """Multi-head attention; rotary embeddings are applied to q and k when tables are given."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        return x.view(B, L, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, cos=None, sin=None, valid=None) -> torch.Tensor:
        """``valid`` (B, S): the keys that may be attended; None = all (the padding of a canvas is then content like
        any other)."""
        q, k, v = self._split(self.q_proj(q_in)), self._split(self.k_proj(kv_in)), self._split(self.v_proj(kv_in))
        if cos is not None:
            q, k = apply_rope_2d(q, cos, sin), apply_rope_2d(k, cos, sin)
        if valid is None:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        return self.out_proj(out.transpose(1, 2).contiguous().view(q_in.shape[0], q_in.shape[1], -1))


class RoPEAssociationBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm_sa, self.sa = nn.LayerNorm(dim), RoPEAttention(dim, heads)
        self.norm_q, self.norm_kv, self.ca = nn.LayerNorm(dim), nn.LayerNorm(dim), RoPEAttention(dim, heads)
        self.norm_gq, self.norm_gkv, self.geo_ca = nn.LayerNorm(dim), nn.LayerNorm(dim), RoPEAttention(dim, heads)
        self.norm_ff, self.ff = nn.LayerNorm(dim), nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, a, b, g, cos, sin):
        an, bn = self.norm_sa(a), self.norm_sa(b)
        a = a + self.sa(an, an, cos, sin)                       # intra-view context
        b = b + self.sa(bn, bn, cos, sin)
        a = a + self.ca(self.norm_q(a), self.norm_kv(b), cos, sin)   # inter-view aggregation
        b = b + self.ca(self.norm_q(b), self.norm_kv(a), cos, sin)
        g = g + self.geo_ca(self.norm_gq(g), self.norm_gkv(torch.cat([a, b], dim=1)))   # global geometry evidence
        a = a + self.ff(self.norm_ff(a))
        b = b + self.ff(self.norm_ff(b))
        return a, b, g + self.ff(self.norm_ff(g))


class RoPESelfBlock(nn.Module):
    """Context of one image: rotary self-attention over its real cells (the padding of the canvas is masked out, so no
    token can read its distance to the content border) and a feed-forward net."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm_sa, self.sa = nn.LayerNorm(dim), RoPEAttention(dim, heads)
        self.norm_ff, self.ff = nn.LayerNorm(dim), nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None, cos, sin) -> torch.Tensor:
        xn = self.norm_sa(x)
        x = x + self.sa(xn, xn, cos, sin, valid)
        return x + self.ff(self.norm_ff(x))


class RoPECoarseMatcher(nn.Module):
    """Global cosine dual-softmax matching at 1/16 + one geometry query token.

    ``readout`` says where the similarity is read off.  ``"cross"`` (the first design): tokens that went through blocks
    of self- and inter-view attention.  ``"self"``: tokens of self-attention within each image only (as many layers as
    half the blocks); in every design but ``"cross"`` the inter-view blocks and the geometry token follow the read-off
    and only build the context.  ``"local"``: descriptors of a small convolution head -- no attention, no position, like
    the coarse features of LoFTR.

    Why ``"local"`` (2026-12-06, pilots p21 / p22, the first with the real MegaDepth / TUM targets): validation coarse
    accuracy 0.558 after 500 updates against 0.25-0.29 for ``"cross"``.  The collapse of the attention designs in the
    pilots p0-p14 (96-98 % of the row maxima at the query's own cell) was not the attention's doing: every one of them
    trained with a batch-wide bug in ``make_targets`` that made the query's own cell the MegaDepth / TUM target -- which
    an attention matcher can copy -- and my explanations of 2026-12-05 ("position carried by the DINOv2 tokens",
    "rolled pairs", "loss interference") were wrong."""

    def __init__(self, in_channels: int = 256, dim: int = 256, layers: int = 4, heads: int = 8,
                 temperature: float = 0.1, roll_bins: int = 72, flow_mode: str = "soft", learn_scale: bool = False,
                 readout: str = "cross", token_detach: bool = False):
        """``flow_mode``: ``soft`` = the confidence-weighted mean of all cells (the original flow, which points to the
        image centre as long as the similarity is flat); ``argmax`` = the cell of the row maximum, refined by its
        3x3 neighbourhood.  ``learn_scale``: the cosine temperature is learned (initialized at ``temperature``)."""
        super().__init__()
        self.dim, self.heads, self.temperature, self.roll_bins = dim, heads, temperature, roll_bins
        if readout not in ("cross", "self", "local"):
            raise ValueError(f"readout must be cross, self or local, not {readout!r}")
        self.flow_mode, self.learn_scale, self.readout = flow_mode, learn_scale, readout
        self.token_detach = token_detach
        if learn_scale:
            self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature)))
        self.proj = nn.Conv2d(in_channels, dim, 1)
        self.geo_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        n_self = max(1, layers // 2) if readout == "self" else 0
        self.self_blocks = nn.ModuleList([RoPESelfBlock(dim, heads) for _ in range(n_self)])
        self.blocks = nn.ModuleList([RoPEAssociationBlock(dim, heads) for _ in range(layers - n_self)])
        self.norm, self.geo_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.norm_ctx = nn.LayerNorm(dim) if readout in ("self", "local") else nn.Identity()
        self.proj_local = nn.Conv2d(in_channels, dim, 1) if readout == "local" else None
        self.local_head = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(), nn.Conv2d(dim, dim, 3, padding=1)) \
            if readout == "local" else None
        self.static_head = nn.Linear(dim, 1)
        self.geo_head = nn.Linear(dim, 11)                      # 6D rotation + translation direction + beta, log rho_max
        self.roll_head = nn.Linear(dim, roll_bins)
        nn.init.zeros_(self.geo_head.weight)
        with torch.no_grad():
            self.geo_head.bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, -0.5]))

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor, stride: int = 16, valid_a=None, valid_b=None):
        B, _, h, w = feat_a.shape
        a = self.proj(feat_a).flatten(2).transpose(1, 2)
        b = self.proj(feat_b).flatten(2).transpose(1, 2)
        cos, sin = rope_2d_freqs(h, w, self.dim // self.heads, feat_a.device, a.dtype)
        # Cosine / temperature: raw dot products of LayerNorm-ed 256-d tokens saturate the softmax (no gradient).
        scale = self.logit_scale.clamp(max=8.0).exp() if self.learn_scale else 1.0 / self.temperature
        if self.readout == "local":
            d_a = self.norm(self.local_head(self.proj_local(feat_a)).flatten(2).transpose(1, 2))
            d_b = self.norm(self.local_head(self.proj_local(feat_b)).flatten(2).transpose(1, 2))
            similarity = torch.einsum("blc,bsc->bls", F.normalize(d_a, dim=-1), F.normalize(d_b, dim=-1)) * scale
            if self.token_detach:                             # the token's heads train the association blocks only, not the encoder
                a, b = a.detach(), b.detach()
            g = self.geo_token.expand(B, -1, -1)
            for blk in self.blocks:                           # inter-view aggregation and the geometry token, after the read-off
                a, b, g = blk(a, b, g, cos, sin)
            a, b = self.norm_ctx(a), self.norm_ctx(b)
        elif self.readout == "self":
            for blk in self.self_blocks:                      # content of each image on its own
                a = blk(a, None if valid_a is None else valid_a.flatten(1) > 0.5, cos, sin)
                b = blk(b, None if valid_b is None else valid_b.flatten(1) > 0.5, cos, sin)
            d_a, d_b = self.norm(a), self.norm(b)
            similarity = torch.einsum("blc,bsc->bls", F.normalize(d_a, dim=-1), F.normalize(d_b, dim=-1)) * scale
            if self.token_detach:                             # the token's heads train the association blocks only, not the encoder
                a, b = a.detach(), b.detach()
            g = self.geo_token.expand(B, -1, -1)
            for blk in self.blocks:                           # inter-view aggregation and the geometry token, after the read-off
                a, b, g = blk(a, b, g, cos, sin)
            a, b = self.norm_ctx(a), self.norm_ctx(b)
        else:
            g = self.geo_token.expand(B, -1, -1)
            for blk in self.blocks:
                a, b, g = blk(a, b, g, cos, sin)
            a, b = self.norm(a), self.norm(b)
            similarity = torch.einsum("blc,bsc->bls", F.normalize(a, dim=-1), F.normalize(b, dim=-1)) * scale
        if valid_a is not None or valid_b is not None:
            mask = torch.ones(B, h * w, device=similarity.device, dtype=torch.bool)
            rows = mask if valid_a is None else valid_a.flatten(1) > 0.5
            cols = mask if valid_b is None else valid_b.flatten(1) > 0.5
            similarity = similarity.masked_fill(~(rows[:, :, None] & cols[:, None, :]), -1e4)
        confidence = similarity.softmax(dim=2) * similarity.softmax(dim=1)
        pts = G.cell_centers(h, w, stride, feat_a.device).flatten(0, 1)
        if self.flow_mode == "soft":
            target = torch.einsum("bls,sc->blc", confidence, pts.to(confidence.dtype)) / confidence.sum(dim=2).clamp_min(1e-9)[..., None]
            match = confidence.max(dim=2).values
        else:
            # The row maximum and its 3x3 neighbourhood: a flat similarity then yields its best cell instead of the centre.
            row = similarity.softmax(dim=2)
            idx = row.argmax(dim=2)
            yy, xx = idx // w, idx % w
            acc, wsum = None, None
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    inside = ((yy + dy) >= 0) & ((yy + dy) < h) & ((xx + dx) >= 0) & ((xx + dx) < w)
                    y, x = (yy + dy).clamp(0, h - 1), (xx + dx).clamp(0, w - 1)
                    wgt = torch.gather(row, 2, (y * w + x)[..., None]).squeeze(-1) * inside.to(row.dtype)
                    pos = pts.view(h, w, 2)[y, x].to(row.dtype)
                    acc = wgt[..., None] * pos if acc is None else acc + wgt[..., None] * pos
                    wsum = wgt if wsum is None else wsum + wgt
            target = acc / wsum.clamp_min(1e-12)[..., None]
            match = row.max(dim=2).values      # the mutual (row x column) probability was tried on 2026-12-06: no better pose from the own matches
        geo = self.geo_head(self.geo_norm(g[:, 0])).float()
        return {
            "pts_a": pts[None].expand(B, -1, -1), "pts_b": pts[None].expand(B, -1, -1),
            "flow_c": target - pts[None].to(target.dtype), "match": match,
            "static_logit_c": self.static_head(a).squeeze(-1), "context": a.transpose(1, 2).reshape(B, self.dim, h, w),
            "similarity": similarity, "roll_logits": self.roll_head(self.geo_norm(g[:, 0])).float(),
            "R_init": G.rot6d_to_matrix(geo[:, :6]), "u_init": F.normalize(geo[:, 6:9], dim=-1, eps=1e-6),
            "parallax_beta": torch.sigmoid(geo[:, 9]), "rho_max": torch.exp(geo[:, 10].clamp(-3.0, 2.0)),
        }


# ---------------------------------------------------------------------------
# 3. 1D epipolar-ray parallax sweep + feature-domain canonicalization (1/8)
# ---------------------------------------------------------------------------

class EpipolarParallaxHead(nn.Module):
    """Match every 1/8 cell of A along its epipolar ray (``num_bins`` parallax values + the homography anchor).

    ``fine_along`` > 0 adds a second pass (``fine_pass``): with 16 log-spaced values the hypotheses lie about a third
    of the distance to the epipole apart, and the first pass could not place a target between them -- with the exact
    pose its flow was still 12-15 px off (median, S2 at pass 13000)."""

    def __init__(self, c8: int = 128, coarse_dim: int = 256, num_bins: int = 16, hidden: int = 192,
                 fine_along: int = 0, fine_reach: float = 1.5, fine_prior: float = 2.0):
        super().__init__()
        self.num_bins, self.k_total = num_bins, num_bins + 1
        self.desc_proj = nn.Conv2d(c8, 128, 1, bias=False)
        self.ctx_proj = nn.Conv2d(coarse_dim, 64, 1, bias=False)
        self.register_buffer("ray_fracs", torch.cat([torch.logspace(-2.0, 0.0, num_bins)]))     # (M,) in (0, 1]
        self.cost_net = nn.Sequential(
            nn.Conv2d(self.k_total + 128 + 64 + 1, hidden, 3, padding=1, bias=False), nn.GroupNorm(16, hidden), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False), nn.GroupNorm(16, hidden), nn.GELU())
        self.hyp_logits = nn.Conv2d(hidden, self.k_total, 1)
        self.log_var_perp = nn.Conv2d(hidden, 1, 3, padding=1)
        self.log_var_para = nn.Conv2d(hidden, 1, 3, padding=1)
        self.visibility = nn.Conv2d(hidden, 1, 3, padding=1)
        self.static = nn.Conv2d(hidden, 1, 3, padding=1)
        self.residual_flow = nn.Conv2d(hidden + 128, 2, 3, padding=1)          # non-rigid residual (zero init)
        nn.init.zeros_(self.residual_flow.weight)
        nn.init.zeros_(self.residual_flow.bias)
        # Second pass: ``fine_along`` samples along the ray on three rows one 1/8 cell apart (see ``fine_pass``).
        self.fine_along, self.fine_reach, self.fine_prior = fine_along, fine_reach, fine_prior
        self.fine_net = None
        if fine_along > 0:
            n_fine = fine_along * 3
            self.fine_net = nn.Sequential(
                nn.Conv2d(n_fine + hidden, hidden // 2, 3, padding=1, bias=False), nn.GroupNorm(8, hidden // 2), nn.GELU(),
                nn.Conv2d(hidden // 2, n_fine, 1))
            nn.init.zeros_(self.fine_net[-1].weight)         # at init the second pass is the sampled similarities under a
            nn.init.zeros_(self.fine_net[-1].bias)           # Gaussian prior on the first estimate (see ``fine_pass``)

    def fine_pass(self, desc_b, desc_a, feat, q_all, probs, q_ego, epipole_b, H_img, W_img):
        """Second pass along the ray.  ``fine_along`` samples centred on the first estimate over +- ``fine_reach``
        spacings of the first-pass hypotheses (the spacing of the two hypotheses next to the most probable one), on
        three rows one 1/8 cell apart, so that a small pose error perpendicular to the ray can be corrected too.  The
        refined target is the probability-weighted mean, written as the first estimate plus a weighted mean of the
        (detached) offsets: the flow losses keep their gradient path to the first pass."""
        B, K, N, _ = q_all.shape
        J = self.fine_along
        with torch.autocast(device_type=feat.device.type, enabled=False):
            best = probs.argmax(dim=1)                                                   # (B, N)
            take = lambda k: torch.gather(q_all, 1, k[:, None, :, None].expand(-1, 1, -1, 2))[:, 0]       # noqa: E731  (B, N, 2)
            spacing = (take((best + 1).clamp(max=K - 1)) - take(best)).norm(dim=-1).clamp(4.0, 256.0)
            ez = epipole_b[:, 2:3]
            epix = epipole_b[:, :2] / torch.where(ez.abs() < 1e-6, torch.full_like(ez, 1e-6), ez)   # the epipole in pixels
            ray = epix[:, None, :] - q_ego
            ray = ray / ray.norm(dim=-1, keepdim=True).clamp_min(1e-6)                   # (B, N, 2) towards the epipole
            across = torch.stack([-ray[..., 1], ray[..., 0]], dim=-1)
            steps = (torch.arange(J, device=q_ego.device) / max(J - 1, 1) - 0.5) * 2.0 * self.fine_reach           # (J,)
            rows = 8.0 * (torch.arange(3, device=q_ego.device) - 1.0)                                # (3,)
            pos = q_ego[:, None, None] + (steps[None, :, None, None] * spacing[:, None, :, None] * ray[:, None, :, :])[:, :, None] \
                + rows[None, None, :, None, None] * across[:, None, None, :, :]                       # (B, J, 3, N, 2)
            # Inside the image, strictly: outside it the sampled descriptor is zero.  The two rows off the ray take part
            # together or not at all -- one alone would pull every estimate of the image border 4 px inwards.
            in_bounds = (pos[..., 0] >= 0.0) & (pos[..., 0] <= W_img - 1.0) \
                & (pos[..., 1] >= 0.0) & (pos[..., 1] <= H_img - 1.0)
            both = in_bounds[:, :, 0] & in_bounds[:, :, 2]
            in_bounds = torch.stack([both, in_bounds[:, :, 1], both], dim=2)
            grid = torch.stack([(2.0 * pos[..., 0] + 1.0) / W_img - 1.0, (2.0 * pos[..., 1] + 1.0) / H_img - 1.0], dim=-1)
            sim = torch.stack([_cosine_at(desc_b, desc_a, grid[:, j].reshape(B, 3 * N, 1, 2), 3) for j in range(J)], dim=1)
            sim = torch.where(in_bounds, sim, torch.full_like(sim, -1.0)).reshape(B, J * 3, N)
            pos_flat, valid = pos.detach().reshape(B, J * 3, N, 2), in_bounds.reshape(B, J * 3, N)
        h8, w8 = feat.shape[-2:]
        # The logits: the net, the sampled similarities (as in the first pass) and a Gaussian prior on the first
        # estimate, ``-fine_prior * (offset / spacing)^2``.  The descriptors of a checkpoint without the second pass do
        # not say where between two hypotheses the truth lies -- its soft arg-max alone doubled the flow error of S2 at
        # pass 20000 (median 18 -> 34 px, 2026-12-06 10:55) -- so the pass starts as the first estimate and has to learn.
        prior = (-self.fine_prior * steps.square()).view(1, J, 1, 1).expand(B, J, 3, N)
        logits = self.fine_net(torch.cat([sim.view(B, J * 3, h8, w8).to(feat.dtype), feat], dim=1)).float().view(B, J, 3, N) + prior
        with torch.autocast(device_type=feat.device.type, enabled=False):
            probs_fine = (logits.reshape(B, J * 3, N) + 4.0 * sim).masked_fill(~valid, -1e4).softmax(dim=1)
            q_fine = q_ego + (probs_fine[..., None] * (pos_flat - q_ego.detach()[:, None])).sum(dim=1)
        return q_fine, {"fine_probs": probs_fine, "fine_targets": pos_flat, "fine_valid": valid}

    def forward(self, feat8_a, feat8_b, context16, H, H_inf, epipole_b, rho_max, parallax_beta, full_hw):
        B, _, h8, w8 = feat8_a.shape
        H_img, W_img = full_hw
        K = self.k_total
        desc_a = F.normalize(self.desc_proj(feat8_a), dim=1)
        desc_b = F.normalize(self.desc_proj(feat8_b), dim=1)

        with torch.autocast(device_type=feat8_a.device.type, enabled=False):
            cells8 = G.cell_centers(h8, w8, 8, feat8_a.device).flatten(0, 1)[None].expand(B, -1, -1)
            parallax = rho_max[:, None] * self.ray_fracs[None, :]
            q_ray, valid_z = G.epipolar_ray_targets(cells8, H_inf, epipole_b, parallax)          # (B, M, N, 2)
            q_h = G.transform_pts(H, cells8)[:, None]                                        # (B, 1, N, 2)
            q_all = torch.cat([q_h, q_ray], dim=1)                                           # (B, K, N, 2)
            valid = torch.cat([torch.ones_like(valid_z[:, :1]), valid_z], dim=1)
            lim = 2.0 * max(H_img, W_img)
            q_all = q_all.clamp(-lim, lim)
            in_bounds = valid & (q_all[..., 0] >= -16.0) & (q_all[..., 0] <= W_img + 15.0) \
                & (q_all[..., 1] >= -16.0) & (q_all[..., 1] <= H_img + 15.0)                 # (B, K, N)
            gx = (2.0 * q_all[..., 0] + 1.0) / W_img - 1.0
            gy = (2.0 * q_all[..., 1] + 1.0) / H_img - 1.0
            grid = torch.stack([gx, gy], dim=-1)
            sampled = F.grid_sample(desc_b.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            sim = (desc_a.float().flatten(2)[:, :, None, :] * sampled).sum(dim=1)             # (B, K, N) cosine
            sim = torch.where(in_bounds, sim, torch.full_like(sim, -1.0))

        ctx8 = F.interpolate(self.ctx_proj(context16), size=(h8, w8), mode="bilinear", align_corners=False)
        beta_map = parallax_beta[:, None, None, None].to(desc_a.dtype).expand(B, 1, h8, w8)
        feat = self.cost_net(torch.cat([sim.view(B, K, h8, w8).to(desc_a.dtype), desc_a, ctx8, beta_map], dim=1))

        with torch.autocast(device_type=feat8_a.device.type, enabled=False):
            logits = self.hyp_logits(feat).float().view(B, K, h8 * w8) + 4.0 * sim
            mask = in_bounds.clone()
            mask[:, 0, :] = True                                           # the plane anchor always exists
            probs = logits.masked_fill(~mask, -1e4).softmax(dim=1)        # (B, K, N)
            q_first = (probs[..., None] * q_all).sum(dim=1)               # (B, N, 2)
            ray_var = (probs * (q_all - q_first[:, None]).square().sum(-1)).sum(dim=1)
        fine = {}
        if self.fine_net is not None:
            q_ego, fine = self.fine_pass(desc_b.float(), desc_a.float().flatten(2), feat, q_all.detach(), probs.detach(), q_first,
                                         epipole_b, H_img, W_img)
        else:
            q_ego = q_first

        with torch.autocast(device_type=feat8_a.device.type, enabled=False):
            # Feature-domain canonicalization: B's descriptor at the predicted rigid target, in A's frame.
            canon_grid = torch.stack([(2.0 * q_ego[..., 0] + 1.0) / W_img - 1.0, (2.0 * q_ego[..., 1] + 1.0) / H_img - 1.0], dim=-1)
            canon_b8 = F.grid_sample(desc_b.float(), canon_grid.view(B, h8, w8, 2), mode="bilinear",
                                     padding_mode="border", align_corners=False)

        delta_res8 = self.residual_flow(torch.cat([feat, canon_b8.to(feat.dtype)], dim=1)).float()
        ray_log_var = ray_var.view(B, 1, h8, w8).clamp(0.25, 400.0).log()
        out = {
            "flow_ego8": (q_ego - cells8).view(B, h8, w8, 2).permute(0, 3, 1, 2),   # full-resolution pixel units
            "delta_res8": delta_res8,
            "log_var_perp8": self.log_var_perp(feat).float().clamp(-4.0, 6.0),
            "log_var_para8": (self.log_var_para(feat).float().clamp(-4.0, 6.0) + 0.5 * ray_log_var).clamp(-4.0, 7.0),
            "visibility8": self.visibility(feat).float(), "static8": self.static(feat).float(),
            "ray_probs": probs.view(B, K, h8, w8), "ray_targets": q_all.detach(), "ray_valid": mask,
            "canonical_feat8_b": canon_b8,
        }
        if fine:
            out["flow_ego8_coarse"] = (q_first - cells8).view(B, h8, w8, 2).permute(0, 3, 1, 2)
            out.update(fine)
        return out


# ---------------------------------------------------------------------------
# 3b. Sub-cell read-out of the coarse matches (S3)
# ---------------------------------------------------------------------------

class SubCellRefine(nn.Module):
    """Sub-cell read-out of the coarse matches: the coarse similarity locates the counterpart of a 1/16 cell of A to
    one cell (16 px).  For every cell the 1/8 descriptors of B are compared with the descriptor of the cell at
    ``window`` x ``window`` positions around the coarse target (one 1/8 cell apart), and the refined target is their
    probability-weighted mean.  The pose solvers read the refined targets; at init the logits are ``4 * cosine``, a
    soft arg-max of the sampled similarities.  (With the true cells in place of the matches the rotation of S2 at pass
    13000 was 0.6 deg instead of 2.8 deg: the pose is bound by the 16 px raster.)"""

    def __init__(self, in_channels: int = 128, dim: int = 128, window: int = 5):
        super().__init__()
        self.window = window
        self.proj_a = nn.Conv2d(in_channels, dim, 1, bias=False)
        self.proj_b = nn.Conv2d(in_channels, dim, 1, bias=False)
        self.net = nn.Sequential(nn.Conv1d(window * window, 32, 1), nn.GELU(), nn.Conv1d(32, window * window, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat8_a, feat8_b, pts_a, target, full_hw):
        """``pts_a`` and ``target``: (B, N, 2) cell centres of A and their coarse targets in B.  Returns the refined
        targets (B, N, 2) -- the coarse target plus a weighted mean of the (detached) sample offsets, so that the
        refine loss also trains the coarse matcher -- and what that loss needs."""
        B, N = pts_a.shape[:2]
        H_img, W_img = full_hw
        k2 = self.window * self.window
        norm = lambda p: torch.stack([(2.0 * p[..., 0] + 1.0) / W_img - 1.0, (2.0 * p[..., 1] + 1.0) / H_img - 1.0], dim=-1)  # noqa: E731
        with torch.autocast(device_type=feat8_a.device.type, enabled=False):
            d_a = F.normalize(self.proj_a(feat8_a).float(), dim=1)
            d_b = F.normalize(self.proj_b(feat8_b).float(), dim=1)
            a = F.grid_sample(d_a, norm(pts_a).reshape(B, N, 1, 2), mode="bilinear", padding_mode="border",
                              align_corners=False).squeeze(-1)                                     # (B, C, N)
            offs = 8.0 * (torch.arange(self.window, device=pts_a.device) - (self.window - 1) / 2)
            oy, ox = torch.meshgrid(offs, offs, indexing="ij")
            pos = (target.detach()[:, None, None, None] + torch.stack([ox, oy], dim=-1)[None, :, :, None]).reshape(B, k2, N, 2)   # (B, k2, N, 2)
            pos5 = pos.view(B, self.window, self.window, N, 2)
            inside = (pos5[..., 0] >= 0.0) & (pos5[..., 0] <= W_img - 1.0) & (pos5[..., 1] >= 0.0) & (pos5[..., 1] <= H_img - 1.0)
            # Window samples enter with their mirror image about the centre: one outer row alone would pull the targets of
            # the image border half a step inwards.
            in_bounds = (inside & inside.flip(1) & inside.flip(2) & inside.flip(1).flip(2)).reshape(B, k2, N)
            sim = _cosine_at(d_b, a, norm(pos).reshape(B, k2 * N, 1, 2), k2)                     # (B, k2, N)
        logits = self.net(sim.to(feat8_a.dtype)).float() + 4.0 * sim
        with torch.autocast(device_type=feat8_a.device.type, enabled=False):
            probs = logits.masked_fill(~in_bounds.view(B, k2, N), -1e4).softmax(dim=1)
            refined = target + (probs[..., None] * (pos - target.detach()[:, None]).view(B, k2, N, 2)).sum(dim=1)
        pos = pos.detach().view(B, k2, N, 2)
        return refined, {"refine_probs": probs, "refine_targets": pos, "refine_valid": in_bounds.view(B, k2, N)}


# ---------------------------------------------------------------------------
# 4. EpiHDec
# ---------------------------------------------------------------------------

class EpiHDec(nn.Module):
    """Matching-native epipolar-homography decoupler."""

    def __init__(self, arch: str = "dinov2_b", dim: int = 256, coarse_layers: int = 4, heads: int = 8,
                 num_ray_bins: int = 16, solver_steps: int = 4, pretrained: bool = True,
                 unfreeze_dino_blocks: int = 2, max_fit_points: int = 1024, roll_bins: int = 72,
                 weights_dir: str | None = None, screen: tuple[int, int] | None = None,
                 flow_mode: str = "soft", learn_scale: bool = False, sweep_detach: str = "none", readout: str = "cross",
                 token_detach: bool = False, solver_samples: int = 384, solver_inlier_px: float = 8.0,
                 solver_polish_steps: int = 0, solver_polish_px: float | None = None,
                 fine_along: int = 0, fine_reach: float = 1.5, fine_prior: float = 2.0, subcell: int = 0,
                 refine_detach: bool | None = None):
        """``screen = (after, keep)``: hypothesis screening of the pose solver -- all seeds take ``after``
        Levenberg-Marquardt steps, then only the ``keep`` best are refined.  Off by default: the solver is bound by the
        number of kernel launches, not by the number of seeds, so screening was not faster in the local measurement.
        ``flow_mode`` / ``learn_scale``: how the coarse matcher reads its matches off the similarity
        (``RoPECoarseMatcher``).  ``sweep_detach``: what the sweep head's losses (flow, ray, variance, visibility) may
        train -- ``none``: everything; ``context``: the coarse matcher no longer through its context map; ``all``: nor
        through the geometry token's parallax range nor through the 1/8 features the sweep head reads, so that only the
        matching loss and the token's own heads train the encoder.
        ``token_detach`` (read-out ``local`` / ``self``): the token's heads train the association blocks only, not the
        encoder -- the matching loss is then the only loss that trains the encoder.
        ``fine_along`` / ``fine_reach`` / ``fine_prior``: the second pass of the sweep head
        (``EpipolarParallaxHead.fine_pass``): its samples, its half-window in spacings of the first-pass hypotheses, the
        weight of its Gaussian prior on the first estimate; off when ``fine_along`` is 0.  ``subcell`` > 0: the sub-cell read-out of the coarse matches (``SubCellRefine``, a ``subcell`` x
        ``subcell`` window); ``refine_detach`` = whether it reads the 1/8 features detached (default: as the sweep
        head does under ``sweep_detach="all"``)."""
        super().__init__()
        self.encoder = HybridMatchingEncoder(arch, pretrained=pretrained, unfreeze_dino_blocks=unfreeze_dino_blocks,
                                             weights_dir=weights_dir)
        c8, c16 = self.encoder.channels[1:]
        self.coarse = RoPECoarseMatcher(c16, dim, coarse_layers, heads, roll_bins=roll_bins, flow_mode=flow_mode, learn_scale=learn_scale,
                                        readout=readout, token_detach=token_detach)
        self.parallax = EpipolarParallaxHead(c8, dim, num_bins=num_ray_bins, fine_along=fine_along, fine_reach=fine_reach,
                                             fine_prior=fine_prior)
        self.refine = SubCellRefine(c8, window=subcell) if subcell > 0 else None
        self.refine_detach = (sweep_detach == "all") if refine_detach is None else bool(refine_detach)
        self.solver_steps, self.max_fit_points, self.roll_bins, self.screen = solver_steps, max_fit_points, roll_bins, screen
        if sweep_detach not in ("none", "context", "all"):
            raise ValueError(f"sweep_detach must be none, context or all, not {sweep_detach!r}")
        self.sweep_detach = sweep_detach
        self.solver_samples = solver_samples       # minimal sets behind the pose solver's sampled hypotheses
        self.solver_inlier_px = solver_inlier_px   # Cauchy radius of the pose solver: coarse matches carry about 5 px of cell noise
        self.solver_polish_steps, self.solver_polish_px = solver_polish_steps, solver_polish_px   # further steps on the winner

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor, K: torch.Tensor, K_target=None,
                valid_a: torch.Tensor | None = None, valid_b: torch.Tensor | None = None,
                teacher_target: torch.Tensor | None = None, teacher_valid: torch.Tensor | None = None):
        """Args:
            image_a, image_b: (B, 3, H, W) ImageNet-normalized RGB, H and W divisible by 16.
            K, K_target: (B, 3, 3) intrinsics of A and B (defaults to K). valid_a, valid_b: (B, 1, H, W) or (B, H, W)
            canvas masks (1 = real image content). teacher_target: (B, L, 2) ground-truth coarse targets and
            teacher_valid: (B, L) cells whose target is a true covisible correspondence (warmup steps).
        """
        B, _, H, W = image_a.shape
        K_b = K if K_target is None else K_target
        fp32 = dict(device_type=image_a.device.type, enabled=False)
        if valid_a is not None and valid_a.dim() == 4:
            valid_a, valid_b = valid_a[:, 0], valid_b[:, 0]
        va = None if valid_a is None else F.avg_pool2d(valid_a[:, None].float(), 16)[:, 0]
        vb = None if valid_b is None else F.avg_pool2d(valid_b[:, None].float(), 16)[:, 0]

        (f4a, f4b), (f8a, f8b), (f16a, f16b) = self.encoder(image_a, image_b)
        del f4a, f4b
        coarse = self.coarse(f16a, f16b, valid_a=va, valid_b=vb)
        pts_a = coarse["pts_a"].float()
        refine = {}
        if self.refine is not None:
            f8a_r, f8b_r = (f8a.detach(), f8b.detach()) if self.refine_detach else (f8a, f8b)
            coarse_target, refine = self.refine(f8a_r, f8b_r, pts_a, pts_a + coarse["flow_c"].float(), (H, W))
        else:
            coarse_target = pts_a + coarse["flow_c"].float()

        # Depth-free dual geometry on the most confident coarse matches.  The solvers are closed-form geometric
        # layers: they receive detached matches and run without a graph (gradients reach the network through
        # the coarse matching, geometry-token and sweep losses; backpropagating through LM steps is unstable).
        with torch.no_grad(), torch.autocast(**fp32):
            K0f, K1f = K.float(), K_b.float()
            pts_a = pts_a.detach()
            weight = (coarse["match"].float().detach() * coarse["static_logit_c"].float().detach().sigmoid()).clamp_min(1e-4)
            target = coarse_target.detach() if teacher_target is None else teacher_target.float().detach()
            if va is not None:
                weight = weight * (va.flatten(1) > 0.5).float()
            if teacher_valid is not None:
                weight = weight * (teacher_valid.float() > 0.5)       # only true correspondences shape the warmup fit
            keep = weight.topk(min(self.max_fit_points, pts_a.shape[1]), dim=1).indices
            pts_fit = torch.gather(pts_a, 1, keep[..., None].expand(-1, -1, 2))
            tgt_fit = torch.gather(target, 1, keep[..., None].expand(-1, -1, 2))
            w_fit = torch.gather(weight, 1, keep)

            Hmat, h_stats = G.fit_homography(pts_fit, tgt_fit, w_fit, iters=self.solver_steps, return_stats=True)
            h_conf = G.homography_confidence(Hmat, pts_fit, tgt_fit, w_fit)
            var_h = torch.nan_to_num(G.homography_uncertainty(h_stats, H // 8, W // 8), nan=1e6, posinf=1e6)
            well_behaved = G.homography_is_well_behaved(Hmat, H, W)
            projected = G.transform_pts(Hmat, pts_fit)
            nw = w_fit / w_fit.sum(dim=1, keepdim=True).clamp_min(1e-6)
            spread = (nw * (projected - (nw[..., None] * projected).sum(dim=1, keepdim=True)).square().sum(-1)).sum(1).sqrt()
            well_behaved = well_behaved & (spread > 0.05 * min(H, W))
            h_conf = torch.where(well_behaved, h_conf, torch.zeros_like(h_conf))
            eye3 = torch.eye(3, device=Hmat.device, dtype=torch.float32)[None].expand(B, -1, -1)
            Hmat = torch.where(well_behaved[:, None, None], Hmat, eye3)

            # Multi-seed 5-DoF Sampson LM.  Rotation seeds: the geometry token and the homography decomposition,
            # each folded by 0 / +-90 / 180-degree in-plane rotations (camera B and camera A side), so that even a
            # large roll is within reach of the LM step limit; direction seeds: token, homography, +-axes.  The solver
            # adds its own seeds (``estimate_relative_pose``: the eight-point candidates and ``solver_samples`` minimal
            # sets of matches) -- on a wide baseline the token and the homography lie outside the LM's basin.
            R_h = G.decompose_rotation(Hmat, K0f)
            R_h = torch.where(well_behaved[:, None, None], R_h, eye3)
            u_h = G.translation_from_homography(Hmat, R_h, K0f, K1f)[0]
            axes = torch.eye(3, device=K0f.device)
            R_tok = coarse["R_init"].float().detach()
            fold_b = [eye3[:1].expand(B, -1, -1)] + [G.rot_z(torch.full((B,), a, device=K0f.device)) for a in (90.0, -90.0, 180.0)]
            fold_a = [eye3[:1].expand(B, -1, -1)] + [G.rot_z(torch.full((B,), a, device=K0f.device)) for a in (90.0, -90.0, 180.0)]
            R_seeds = torch.stack([f @ R_tok for f in fold_b] + [R_tok @ f for f in fold_a[1:]] + [f @ R_h for f in fold_b], 1)
            u_seeds = torch.stack([coarse["u_init"].float().detach(), u_h, -u_h]
                                  + [axes[i][None].expand(B, -1) for i in range(3)]
                                  + [-axes[i][None].expand(B, -1) for i in range(3)], 1)         # (B, 8, 3)
            n_r, n_u = R_seeds.shape[1], u_seeds.shape[1]
            R_ref, u_ref, Emat, Fmat, e_stats, best_seed = G.estimate_relative_pose(
                pts_fit, tgt_fit, w_fit, K0f, K1f,
                R_seeds[:, :, None].expand(B, n_r, n_u, 3, 3).reshape(B, n_r * n_u, 3, 3),
                u_seeds[:, None, :].expand(B, n_r, n_u, 3).reshape(B, n_r * n_u, 3),
                iters=self.solver_steps, inlier_px=self.solver_inlier_px, screen=self.screen, samples=self.solver_samples,
                reference=(R_h, h_conf), polish_steps=self.solver_polish_steps, polish_px=self.solver_polish_px)

            H_inf = K1f @ R_ref @ torch.linalg.inv(K0f)                               # K_B R K_A^-1
            epipole_b = torch.einsum("bij,bj->bi", K1f, u_ref)                                    # K_B u
            pix = G.pixel_grid(H, W, image_a.device).flatten(0, 1)[None].expand(B, -1, -1)
            flow_h = (G.transform_pts(Hmat, pix) - pix).view(B, H, W, 2).permute(0, 3, 1, 2)
            flow_h = flow_h.clamp(-2.0 * max(H, W), 2.0 * max(H, W))

        ctx = coarse["context"] if self.sweep_detach == "none" else coarse["context"].detach()
        rho_max, parallax_beta = coarse["rho_max"], coarse["parallax_beta"]
        if self.sweep_detach == "all":
            rho_max, parallax_beta = rho_max.detach(), parallax_beta.detach()
            f8a, f8b = f8a.detach(), f8b.detach()          # the sweep head reads the 1/8 features straight from the encoder
        ray = self.parallax(f8a, f8b, ctx, Hmat, H_inf, epipole_b, rho_max, parallax_beta, (H, W))
        up = lambda t: F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)
        flow_ego, flow_res = up(ray["flow_ego8"]), up(ray["delta_res8"])
        outputs = {
            "H": Hmat, "H_confidence": h_conf, "H_variance8": var_h, "H_well_behaved": well_behaved,
            "H_inf": H_inf, "epipole_b": epipole_b, "best_seed": best_seed,
            "R_init": coarse["R_init"], "u_init": coarse["u_init"],
            "rotation": R_ref, "translation": u_ref, "E": Emat, "F": Fmat, "E_confidence": e_stats["inlier_ratio"],
            "pose_cov5": e_stats["cov5"], "sampson_variance": e_stats["sampson_var"],
            "parallax_beta": coarse["parallax_beta"], "rho_max": coarse["rho_max"],
            "roll_logits": coarse["roll_logits"],
            "flow_ego": flow_ego, "flow_residual": flow_res, "flow_obs": flow_ego + flow_res, "flow_h": flow_h,
            "log_var_perp": up(ray["log_var_perp8"]), "log_var_para": up(ray["log_var_para8"]),
            "log_variance": up(0.5 * (ray["log_var_perp8"] + ray["log_var_para8"])),
            "visibility": up(ray["visibility8"]), "static": up(ray["static8"]),
            "ray_probs": ray["ray_probs"], "ray_targets": ray["ray_targets"], "ray_valid": ray["ray_valid"],
            "canonical_feat8_b": ray["canonical_feat8_b"],
            "coarse_match": coarse["match"].float(), "coarse_flow": coarse["flow_c"].float(),
            "coarse_pts": coarse["pts_a"].float(), "coarse_target": coarse_target.float().detach(),
            "coarse_static_logit": coarse["static_logit_c"].float(), "coarse_similarity": coarse["similarity"].float(),
        }
        if refine:                                   # what the refine loss reads; the solvers got the refined targets
            outputs.update(refine)
        if "fine_probs" in ray:                      # the second pass of the sweep head and its first estimate
            outputs.update({k: ray[k] for k in ("fine_probs", "fine_targets", "fine_valid")})
            outputs["flow_ego_coarse"] = up(ray["flow_ego8_coarse"])
        return outputs

    @torch.no_grad()
    def roll(self, outputs) -> tuple[torch.Tensor, torch.Tensor]:
        """(B,) estimated in-plane roll in degrees (-180, 180] and its confidence in [0, 1] (peak probability)."""
        probs = outputs["roll_logits"].softmax(dim=-1)
        angles = torch.arange(self.roll_bins, device=probs.device, dtype=torch.float32) * (360.0 / self.roll_bins)
        rad = torch.deg2rad(angles)
        vec = torch.complex((probs * torch.cos(rad)).sum(-1), (probs * torch.sin(rad)).sum(-1))
        return torch.rad2deg(torch.angle(vec)), torch.abs(vec)

    @torch.no_grad()
    def gate(self, outputs) -> torch.Tensor:
        """(B,) reliability in [0, 1]: geometric inlier support (homography or epipolar) x pose sharpness."""
        geom_conf = torch.maximum(outputs["H_confidence"], outputs["E_confidence"])
        rot_std = outputs["pose_cov5"][:, :3, :3].diagonal(dim1=1, dim2=2).clamp_min(1e-12).sqrt().mean(dim=1)
        pose_term = torch.sigmoid((math.radians(10.0) - rot_std) / math.radians(5.0))
        return torch.clamp(geom_conf / 0.45, max=1.0) * pose_term


def count_parameters(module: nn.Module) -> dict:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"parameters_millions": total / 1e6, "trainable_millions": trainable / 1e6}
