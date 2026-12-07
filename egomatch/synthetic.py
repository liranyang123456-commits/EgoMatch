"""Synthetic rigid-plane pairs with exact ground truth.

A textured plane ``n . X = d`` seen by two cameras is rendered with the plane-induced homography, so images,
depth, pose, validity and the rigid ego flow are all mutually exact.  Used by the unit tests, the VRAM probe and
quick learning sanity checks; it is *not* a training source.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import geometry as G
from .decoupler import normalize_image


def _blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(3 * sigma))
    k = torch.arange(-radius, radius + 1, dtype=torch.float32)
    g = torch.exp(-0.5 * (k / sigma) ** 2)
    g = g / g.sum()
    C = image.shape[1]
    x = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode="replicate"), g.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), g.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)


def synthetic_batch(batch: int, height: int, width: int, device, seed: int = 0, texture_seed: int | None = None,
                    rotation_scale=(0.12, 0.12, 0.5), translation_scale=0.15) -> dict:
    """Item dict in the ``egomatch.data`` layout (already on ``device``): images are ImageNet-normalized RGB."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tgen = torch.Generator(device="cpu").manual_seed(seed if texture_seed is None else texture_seed)
    image_a = _blur(torch.rand(batch, 3, height, width, generator=tgen), 1.2)
    f = 0.8 * width
    K = torch.tensor([[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]])
    K = K[None].expand(batch, -1, -1).contiguous()

    omega = torch.randn(batch, 3, generator=gen) * torch.tensor(rotation_scale)[None]
    # Rodrigues -> rotation matrix (batched)
    theta = omega.norm(dim=1, keepdim=True).clamp_min(1e-8)
    axis = omega / theta
    cos, sin = torch.cos(theta), torch.sin(theta)                                # (B, 1)
    cross = torch.zeros(batch, 3, 3)
    cross[:, 0, 1], cross[:, 0, 2] = -axis[:, 2], axis[:, 1]
    cross[:, 1, 0], cross[:, 1, 2] = axis[:, 2], -axis[:, 0]
    cross[:, 2, 0], cross[:, 2, 1] = -axis[:, 1], axis[:, 0]
    eye = torch.eye(3)[None]
    outer = axis[:, :, None] * axis[:, None, :]
    R = eye * cos[..., None] + (1 - cos)[..., None] * outer + sin[..., None] * cross
    t = torch.randn(batch, 3, generator=gen) * translation_scale
    t = t / t.norm(dim=1, keepdim=True) * (0.4 + 0.6 * torch.rand(batch, 1, generator=gen)) * translation_scale * 2.0

    n = torch.nn.functional.normalize(torch.tensor([[0.15, -0.1, 1.0]]), dim=-1).expand(batch, -1)
    d = 2.0
    K_inv = torch.linalg.inv(K)
    pix = G.pixel_grid(height, width).flatten(0, 1)[None].expand(batch, -1, -1)
    rays = torch.einsum("bij,bnj->bni", K_inv, torch.cat([pix, torch.ones_like(pix[..., :1])], -1))
    depth0 = d / (rays * n[:, None, :]).sum(-1)                                   # (B, H*W)
    n1 = torch.einsum("bij,bj->bi", R, n)
    d1 = d + (n * t).sum(-1)
    depth1 = d1[:, None] / (rays * n1[:, None, :]).sum(-1)

    H_plane = K @ (R + t[:, :, None] @ n[:, None, :] / d) @ K_inv                 # plane-induced homography A -> B
    image_b = G.warp_image(image_a, H_plane)
    valid1 = (G.warp_image(torch.ones(batch, 1, height, width), H_plane) > 0.999)[:, 0]
    T = eye.expand(batch, -1, -1).clone()
    T = torch.cat([torch.cat([R, t[:, :, None]], dim=2), torch.tensor([0.0, 0.0, 0.0, 1.0])[None, None, :].expand(batch, -1, -1)], dim=1)

    ones = torch.ones(batch, height, width)
    return {
        "image0": normalize_image(image_a).to(device), "image1": normalize_image(image_b).to(device),
        "K0": K.to(device), "K1": K.to(device), "T_0to1": T.to(device),
        "depth0": depth0.view(batch, height, width).to(device), "depth1": depth1.view(batch, height, width).to(device),
        "valid0": ones.to(device), "valid1": valid1.to(device), "static0": ones.to(device),
        "flow_obs0": torch.zeros(batch, 2, height, width).to(device),
        "has_flow": torch.zeros(batch).to(device), "source": torch.zeros(batch).to(device),
        "H_plane": H_plane.to(device),
    }
