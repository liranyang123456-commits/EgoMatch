"""Differentiable weighted pose solver.

Adapted from the Levenberg-Marquardt solver of the user's EgoRecon model
(``L:/ego_motion_re3D/scripts/egorecon_model.py``). Changes: scale-invariant damping, configurable step
limits, and the final normal matrix / residual variance are returned so the pose covariance is available.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def skew_rotation(vector: torch.Tensor) -> torch.Tensor:
    """(..., 3) rotation vectors -> (..., 3, 3) rotation matrices through the matrix exponential (FP32)."""
    vector = vector.float()
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    matrix = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(*vector.shape[:-1], 3, 3)
    return torch.matrix_exp(matrix)


def project_points(points: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor, intrinsic: torch.Tensor):
    """points (B, N, 3) in camera A -> pixel (B, N, 2) in camera B and 3D points (B, N, 3) in camera B."""
    next_points = torch.einsum("bij,bnj->bni", rotation, points) + translation[:, None]
    z = next_points[..., 2]
    z = torch.where(z.abs() < 1e-4, torch.full_like(z, 1e-4), z)
    u = intrinsic[:, 0, 0].view(-1, 1) * next_points[..., 0] / z + intrinsic[:, 0, 2].view(-1, 1)
    v = intrinsic[:, 1, 1].view(-1, 1) * next_points[..., 1] / z + intrinsic[:, 1, 2].view(-1, 1)
    return torch.stack([u, v], dim=-1), next_points


class DifferentiablePoseSolver(nn.Module):
    """Refine (R, t) so that the rigid reprojection flow of ``depth`` explains ``observed_flow``, in a
    weighted least-squares sense. Pixels that disagree with the dominant rigid motion (moving objects,
    deforming tissue, wrong flow) end up with a large residual and contribute little.

    All inputs are float32 at the solver resolution. ``pixel_grid`` (B, N, 2) holds pixel centers of the
    solver grid expressed in those (downsampled) pixel units.
    """

    def __init__(self, steps: int = 3, max_rotation_step: float = 0.1, max_translation_step: float = 1.0,
                 damping: float = 1e-3):
        super().__init__()
        self.steps = steps
        self.max_rotation_step = max_rotation_step
        self.max_translation_step = max_translation_step
        self.damping = damping

    def forward(self, depth, observed_flow, weights, intrinsic, seed_rotation, seed_translation, pixel_grid):
        batch = depth.shape[0]
        rotation, translation = seed_rotation, seed_translation
        depth = depth.reshape(batch, -1)
        observed_flow = observed_flow.permute(0, 2, 3, 1).reshape(batch, -1, 2)
        weights = weights.reshape(batch, -1)
        pixel_grid = pixel_grid.reshape(batch, -1, 2).expand(batch, -1, -1)
        count = (weights > 0).sum(dim=1, keepdim=True).to(weights.dtype)
        weights = weights * count / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        rays = torch.stack([
            (pixel_grid[..., 0] - intrinsic[:, 0, 2, None]) / intrinsic[:, 0, 0, None],
            (pixel_grid[..., 1] - intrinsic[:, 1, 2, None]) / intrinsic[:, 1, 1, None],
        ], dim=-1)
        points = depth[..., None] * torch.cat([rays, torch.ones_like(rays[..., :1])], dim=-1)

        def cost_of(residual):
            return (residual.square().sum(dim=-1) * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)

        for _ in range(self.steps):
            predicted, next_points = project_points(points, rotation, translation, intrinsic)
            residual = observed_flow - (predicted - pixel_grid)
            best_cost = cost_of(residual).detach()
            x, y = next_points[..., 0], next_points[..., 1]
            z = next_points[..., 2]
            fx = intrinsic[:, 0, 0].view(-1, 1)
            fy = intrinsic[:, 1, 1].view(-1, 1)
            jacobian_rotation = -torch.stack([
                fx * x * y / z.square(), -fx * (1.0 + x.square() / z.square()), fx * y / z,
                fy * (1.0 + y.square() / z.square()), -fy * x * y / z.square(), -fy * x / z,
            ], dim=-1).reshape(*x.shape, 2, 3)
            jacobian_translation = torch.stack([
                fx / z, torch.zeros_like(z), -fx * x / z.square(),
                torch.zeros_like(z), fy / z, -fy * y / z.square(),
            ], dim=-1).reshape(*x.shape, 2, 3)
            jacobian = torch.cat([jacobian_rotation, jacobian_translation], dim=-1)
            hessian = torch.einsum("bnki,bnkj,bn->bij", jacobian, jacobian, weights)
            right = torch.einsum("bnki,bnk,bn->bi", jacobian, residual, weights)
            # Relative damping keeps the step well behaved whatever the image size or number of valid pixels.
            regularizer = self.damping * torch.diagonal(hessian, dim1=1, dim2=2)
            delta = torch.linalg.solve(hessian + torch.diag_embed(regularizer) + 1e-9 * torch.eye(6, device=depth.device)[None],
                                       right.unsqueeze(-1)).squeeze(-1)
            rotation_delta = delta[:, :3].clamp(-self.max_rotation_step, self.max_rotation_step)
            translation_delta = delta[:, 3:].clamp(-self.max_translation_step, self.max_translation_step)
            for scale in [1.0, 0.5, 0.25, 0.125, 0.0625]:
                candidate_rotation = rotation @ skew_rotation(scale * rotation_delta)
                candidate_translation = translation + scale * translation_delta
                candidate_predicted, _ = project_points(points, candidate_rotation, candidate_translation, intrinsic)
                candidate_cost = cost_of(observed_flow - (candidate_predicted - pixel_grid)).detach()
                accept = candidate_cost < best_cost
                rotation = torch.where(accept[:, None, None], candidate_rotation, rotation)
                translation = torch.where(accept[:, None], candidate_translation, translation)
                best_cost = torch.where(accept, candidate_cost, best_cost)
        predicted, _ = project_points(points, rotation, translation, intrinsic)
        residual = observed_flow - (predicted - pixel_grid)
        with torch.no_grad():
            normal = torch.einsum("bnki,bnkj,bn->bij", jacobian, jacobian, weights)
            dof = 2.0 * weights.sum(dim=1).clamp_min(1.0)
            variance = (residual.square().sum(dim=-1) * weights).sum(dim=1) / dof
        return rotation, translation, (predicted - pixel_grid), normal, variance
