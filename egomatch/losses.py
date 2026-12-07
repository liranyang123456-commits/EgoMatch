"""Depth-free matching-native ground truth and training losses for EpiHDec.

No monocular depth is predicted.  Supervision is pure two-view matching geometry:
  * 1/16 coarse dual-softmax matching (LoFTR-style Gaussian cell tolerance)
  * geometry query token: 6D rotation, translation direction, in-plane roll (circular cross-entropy)
  * refined 5-DoF pose (rotation angle, Sampson epipolar distance of static cells) and dominant homography
  * 1D epipolar-ray hypothesis cross-entropy + rigid ego-flow / non-rigid observed-flow robust regression
  * anisotropic (perpendicular / along-ray) variance NLL, visibility and static-rigidity BCE
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import geometry as G
from .conditioning import sample_flow


def masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over the valid entries; values elsewhere are ignored even when they are NaN or infinite."""
    valid = valid.to(values.dtype)
    return torch.where(valid > 0.5, values, torch.zeros_like(values)).sum() / valid.sum().clamp_min(1.0)


def pair_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean per sample over its valid entries, then over the samples that have one: every pair counts once, whatever the
    number of its valid cells.  (A mean over all valid cells let the simulation pairs -- a static camera, nearly the whole
    canvas valid -- carry about four fifths of the coarse loss; the coarse matcher learned them alone and got worse than
    at its init on MegaDepth and TUM, 2026-12-05.)  Invalid entries are ignored even when they are NaN or infinite."""
    axes = tuple(range(1, values.dim()))
    valid = (valid > 0.5).to(values.dtype)
    count = valid.sum(dim=axes)
    per = torch.where(valid > 0.5, values, torch.zeros_like(values)).sum(dim=axes) / count.clamp_min(1.0)
    has = (count > 0).to(per.dtype)
    return (per * has).sum() / has.sum().clamp_min(1.0)


def robust(error_norm: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(error_norm.square() + 0.1 ** 2) - 0.1


def make_targets(batch: dict, coarse_stride: int = 16, fine_stride: int = 8) -> dict:
    """Everything EpiHDec is trained against, built on the GPU from (depth, T_0to1, K, optional observed flow).

    Depth is divided by the mean valid depth of image A, so translations of SfM, RGB-D and simulation sources share
    one scale.  ``has_flow`` sources (non-rigid / dynamic) bring their own observed flow and visibility.
    """
    depth0, depth1 = batch["depth0"].float(), batch["depth1"].float()
    # A few simulation files carry no depth at all and some MegaDepth maps contain infinite values: both stay
    # finite here, every mask below is then simply empty for such a sample.
    depth0 = torch.where(torch.isfinite(depth0), depth0, torch.zeros_like(depth0))
    depth1 = torch.where(torch.isfinite(depth1), depth1, torch.zeros_like(depth1))
    valid_depth0 = (depth0 > 1e-6) & (batch["valid0"] > 0.5)
    unit = (depth0 * valid_depth0).sum(dim=(1, 2)) / valid_depth0.sum(dim=(1, 2)).clamp_min(1.0)
    unit = torch.where(torch.isfinite(unit) & (unit > 1e-9), unit, torch.ones_like(unit))
    depth0n, depth1n = depth0 / unit[:, None, None], depth1 / unit[:, None, None]
    R = batch["T_0to1"][:, :3, :3].float()
    t = batch["T_0to1"][:, :3, 3].float() / unit[:, None]
    K0, K1 = batch["K0"].float(), batch["K1"].float()

    ego_flow, points_b, uv_b = G.flow_from_pose_depth(depth0n, R, t, K0, K1)
    has_flow = batch["has_flow"] > 0.5
    has_depth1 = (depth1n > 1e-6).flatten(1).any(dim=1) & ~has_flow
    covisible = G.covisibility(points_b, uv_b, depth1n, check_depth=has_depth1[:, None, None])
    inside_a = valid_depth0 & (batch["valid0"] > 0.5)
    identity_flow = batch["flow_id0"].float() if "flow_id0" in batch else torch.zeros_like(ego_flow)   # same pixel of the original image in B
    # Per SAMPLE: a batch mixes sources with their own flow and depth-only sources, whose ``flow_obs0`` is a zero placeholder.
    # (Before 2026-12-06 this was decided for the whole batch -- ``if has_flow.any()`` -- and the depth-only samples got the
    # placeholder: their coarse target was their own cell, the first run's matcher was taught "the target is where the
    # query is" on MegaDepth and TUM, and the teacher forcing fed identity correspondences to the solvers.)
    observed_gt = torch.where(has_flow[:, None, None, None], batch["flow_obs0"].float(), ego_flow)   # (B, 1, 1, 1) against (B, 2, H, W)
    valid_observed = inside_a & covisible
    static = batch["static0"] > 0.5
    valid_ego = valid_observed & static
    # The relative pose is known for every pair, also for tissue-only pairs (camera still): a valid identity request.
    valid_pose = (valid_observed.flatten(1).sum(1) > 200).float()
    static_is_informative = bool((batch["static0"] < 0.5).any() and (batch["static0"] > 0.5).any())

    B, _, H, W = ego_flow.shape

    def cells_at(stride):
        cells = G.cell_centers(H // stride, W // stride, stride, ego_flow.device).flatten(0, 1)[None].expand(B, -1, -1)
        valid = (F.avg_pool2d(valid_observed[:, None].float(), stride)[:, 0] > 0.6).flatten(1)
        stat = (F.avg_pool2d(valid_ego[:, None].float(), stride)[:, 0] > 0.6).flatten(1)
        return (cells, valid, stat, cells + sample_flow(observed_gt, cells, (H, W)), cells + sample_flow(ego_flow, cells, (H, W)),
                cells + sample_flow(identity_flow, cells, (H, W)))

    cells, cell_valid, cell_static, target_cells, ego_target_cells, identity_cells = cells_at(coarse_stride)
    cells8, cell_valid8, cell_static8, target_cells8, ego_target_cells8, _ = cells_at(fine_stride)
    return {
        "R": R, "t": t, "u_gt": F.normalize(t, dim=-1, eps=1e-8), "unit": unit, "K0": K0, "K1": K1,
        "roll_deg": G.roll_deg_of_rotation(R, K0, H, W),
        "ego_flow": ego_flow, "observed_flow": observed_gt,
        "valid_observed": valid_observed[:, None], "valid_ego": valid_ego[:, None], "valid_pose": valid_pose,
        "has_ego_pixels": (valid_ego.flatten(1).sum(1) > 200),
        "static": static[:, None].float(), "static_is_informative": static_is_informative,
        "cells": cells, "target_cells": target_cells, "ego_target_cells": ego_target_cells,
        "cell_valid": cell_valid, "cell_static": cell_static, "stride": coarse_stride, "identity_cells": identity_cells,
        "cells8": cells8, "target_cells8": target_cells8, "ego_target_cells8": ego_target_cells8,
        "cell_valid8": cell_valid8, "cell_static8": cell_static8, "fine_stride": fine_stride,
    }


def _coarse_matching_loss(similarity: torch.Tensor, target: torch.Tensor, pts_b: torch.Tensor,
                          valid: torch.Tensor, stride: int, reduction: str = "pair", min_motion_cells: float = 0.0,
                          anchor: torch.Tensor | None = None, columns: str = "all") -> torch.Tensor:
    """Dual-softmax confidence must concentrate on the true cell of B, with a Gaussian tolerance of ~one cell.
    ``reduction``: ``pair`` = every pair counts once (see ``pair_mean``), ``cell`` = a mean over all valid cells.
    ``min_motion_cells`` > 0 leaves cells whose true target lies closer than that to the query's own cell out of the
    loss: "the target is where the query is" is otherwise free to learn from the position the tokens carry, and every
    coarse matcher of the pilots p0-p10 stopped there (2026-12-05).  ``anchor`` (the cell grid, as ``pts_b``) adds a second
    reference: under the camera view augmentation it is ``identity_cells``, the pixel of B that shows the same point of the
    original image as the query, and a cell whose target lies close to it did not move, whatever the shift of the views.
    Both references are needed: against the own cell alone the loss rewarded "the pixel the query had before the shift"
    (pilots p11-p15: a quick gain, then a slow loss), against the same pixel alone it rewarded "the query's own cell"
    whenever the shift of the views cancelled the motion (pilot p16: 0.29 -> 0.03 within 100 passes)."""
    if min_motion_cells > 0.0:
        moved = torch.linalg.vector_norm(target - pts_b, dim=-1) >= min_motion_cells * stride
        if anchor is not None:
            moved = moved & (torch.linalg.vector_norm(target - anchor, dim=-1) >= min_motion_cells * stride)
        valid = valid * moved.to(valid.dtype)
    if columns == "supervised":
        # the column softmax competes among the supervised cells only: every other cell of A takes part otherwise (cells
        # without a counterpart in B are pushed away from the cells of B they resemble, a cell that stays put loses its answer)
        similarity = similarity.masked_fill(~(valid > 0.5)[..., None], -1e4)
    confidence = similarity.softmax(dim=2) * similarity.softmax(dim=1)
    sigma = 0.8 * stride
    weight = torch.exp(-(pts_b[:, None, :, :] - target[:, :, None, :]).square().sum(-1) / (2 * sigma * sigma))
    weight = weight * valid[..., None]
    weight = weight / weight.sum(dim=2, keepdim=True).clamp_min(1e-6)
    rows = valid.float()
    loss = -(weight * confidence.clamp_min(1e-9).log()).sum(dim=2)
    return pair_mean(loss, rows) if reduction == "pair" else (loss * rows).sum() / rows.sum().clamp_min(1.0)


def circular_cross_entropy(logits: torch.Tensor, angle_deg: torch.Tensor, sigma_deg: float = 5.0) -> torch.Tensor:
    """von Mises cross-entropy over equally spaced angle bins (mean over the batch)."""
    bins = logits.shape[-1]
    centers = torch.arange(bins, device=logits.device, dtype=torch.float32) * (2 * math.pi / bins)
    kappa = 1.0 / math.radians(sigma_deg) ** 2
    delta = centers[None, :] - torch.deg2rad(angle_deg)[:, None]
    label = torch.softmax(kappa * torch.cos(delta), dim=-1)
    return -(label * logits.float().log_softmax(dim=-1)).sum(dim=-1).mean()


def decoupler_losses(outputs: dict, targets: dict, weights: dict | None = None, detach_parts: bool = True,
                    reduction: str = "pair", min_motion_cells: float = 0.0, straight_roll_max: float | None = None,
                    coarse_columns: str = "all") -> dict:
    """``parts`` are returned detached unless ``detach_parts`` is False (needed to back-propagate one term alone).
    ``reduction`` = ``pair`` reduces the per-cell losses per pair (``pair_mean``), ``cell`` over all valid cells of the batch
    (the first design); the per-pose losses and the metrics are the same in both.
    ``straight_roll_max`` (degrees): pairs whose relative roll reaches the limit get no matching or geometry loss -- at test
    time they are de-rolled first and everything else is estimated on the de-rolled pair -- only the roll head learns from
    them; ``None`` (default) = every pair everywhere."""
    # The geometric solvers are detached (closed-form layers): only the geometry query token carries gradients,
    # so the pose losses act on its outputs; the refined pose is reported as a metric.
    w = {"coarse": 1.0, "ray": 1.0, "ego": 1.0, "observed": 0.5, "rotation_init": 0.15,
         "translation_dir": 0.10, "roll": 0.20, "variance": 0.05, "visibility": 0.10, "static": 0.20,
         "fine": 1.0, "refine": 1.0}
    w.update(weights or {})

    valid_obs, valid_ego = targets["valid_observed"], targets["valid_ego"]
    valid_pose, cell_valid, straight = targets["valid_pose"], targets["cell_valid"], None
    pose_all = targets["valid_pose"]                       # the roll head learns from every pair, rolled or not
    if straight_roll_max is not None:
        straight = (((targets["roll_deg"] + 180.0) % 360.0 - 180.0).abs() < straight_roll_max).to(valid_pose.dtype)   # (B,)
        valid_obs, valid_ego = valid_obs * straight[:, None, None, None], valid_ego * straight[:, None, None, None]
        valid_pose, cell_valid = valid_pose * straight, cell_valid * straight[:, None]
    # sqrt(d^2 + eps): the gradient of a norm at an exactly zero error vector is 0 / 0 = NaN, and it reached the
    # weights although the entry was masked out (0 * NaN = NaN).
    err_obs = (outputs["flow_obs"] - targets["observed_flow"]).square().sum(dim=1, keepdim=True).clamp_min(1e-12).sqrt()
    err_ego = (outputs["flow_ego"] - targets["ego_flow"]).square().sum(dim=1, keepdim=True).clamp_min(1e-12).sqrt()
    # Anisotropic variance NLL on the *detached*, clipped residual (the gradient of a Gaussian NLL is ~err^2).
    clipped_ego2 = err_ego.detach().square().clamp(max=60.0 ** 2)      # beyond 60 px: a wrong prior, not a variance target
    log_vp, log_vl = outputs["log_var_perp"], outputs["log_var_para"]
    B, _, H, W = targets["ego_flow"].shape
    pose_denom = valid_pose.sum().clamp_min(1.0)

    rot_err_init = G.rotation_error_deg(targets["R"], outputs["R_init"], margin=1e-6)
    rot_err_ref = G.rotation_error_deg(targets["R"], outputs["rotation"])
    sampson_c = G.sampson_distance(outputs["F"], targets["cells"], targets["ego_target_cells"]).abs()
    cell_mean = pair_mean if reduction == "pair" else masked_mean
    parts = {
        "ego": cell_mean(robust(err_ego), valid_ego),
        "observed": cell_mean(robust(err_obs), valid_obs),
        "rotation_init": (rot_err_init * valid_pose).sum() / pose_denom,
        "roll": circular_cross_entropy(outputs["roll_logits"], targets["roll_deg"]) * pose_all.mean(),
        "variance": 0.5 * (cell_mean(0.5 * (torch.exp(-log_vl) * clipped_ego2 + log_vl), valid_ego)
                           + cell_mean(0.5 * (torch.exp(-log_vp) * (0.25 * clipped_ego2) + log_vp), valid_ego)),
        "visibility": F.binary_cross_entropy_with_logits(outputs["visibility"], valid_obs.to(outputs["visibility"].dtype)),
    }
    t_gt = targets["t"]
    enough_baseline = (valid_pose > 0.5) & (torch.linalg.vector_norm(t_gt, dim=1) > 0.02)
    if enough_baseline.any():
        # arccos' blows up at +-1: keep the argument 1e-6 away from both ends
        cos_init = F.cosine_similarity(outputs["u_init"], t_gt, dim=1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        ang_init = torch.rad2deg(torch.arccos(cos_init))
        parts["translation_dir"] = (torch.where(enough_baseline, ang_init, torch.zeros_like(ang_init))).sum() / enough_baseline.sum()
    else:
        parts["translation_dir"] = outputs["u_init"].sum() * 0.0

    pts_b = G.cell_centers(H // targets["stride"], W // targets["stride"], targets["stride"], t_gt.device).flatten(0, 1)[None].expand(B, -1, -1)
    parts["coarse"] = _coarse_matching_loss(outputs["coarse_similarity"], targets["target_cells"], pts_b,
                                            cell_valid, targets["stride"], reduction, min_motion_cells,
                                            targets.get("identity_cells") if min_motion_cells > 0.0 else None, coarse_columns)
    err_h = torch.linalg.vector_norm(G.transform_pts(outputs["H"], targets["cells"]) - targets["ego_target_cells"], dim=-1)

    # 1D epipolar-ray hypotheses: the hypothesis nearest to the ground-truth static target gets the probability mass.
    ray_logits = outputs["ray_probs"].clamp_min(1e-9).log()                # (B, K, h8, w8)
    Bk, K, h8, w8 = ray_logits.shape
    ray_logits = ray_logits.view(Bk, K, -1)
    dist2 = (outputs["ray_targets"] - targets["ego_target_cells8"][:, None]).square().sum(-1)   # (B, K, N)
    label = torch.exp(-dist2 / (2 * 4.0 ** 2)) * outputs["ray_valid"].float()
    reachable = label.max(dim=1).values > 0.2
    label = label / label.sum(dim=1, keepdim=True).clamp_min(1e-9)
    ray_mask = reachable & targets["cell_static8"]
    if straight is not None:
        ray_mask = ray_mask * straight[:, None]
    parts["ray"] = (cell_mean(-(label * ray_logits).sum(dim=1), ray_mask) if reduction == "pair"
                    else (-(label * ray_logits).sum(dim=1) * ray_mask.float()).sum() / ray_mask.float().sum().clamp_min(1.0))

    if targets["static_is_informative"]:
        parts["static"] = F.binary_cross_entropy_with_logits(outputs["static"], targets["static"])
    else:
        parts["static"] = outputs["static"].sum() * 0.0

    # S3 heads, present only when the model has them (the default weights are 1.0):
    #   fine: the second pass of the sweep head -- the fine sample nearest the static target gets the mass;
    #   refine: the sub-cell read-out -- the sample nearest the static target of the 1/16 cell gets the mass.
    # A cell counts when a sample lies within reach of the truth (a Gaussian of ``sigma`` px has mass 0.2 at 1.8 sigma).
    for name, sigma in (("fine", 3.0), ("refine", 4.0)):
        if f"{name}_probs" not in outputs:
            continue
        truth = targets["ego_target_cells8"] if name == "fine" else targets["ego_target_cells"]
        probs_h = outputs[f"{name}_probs"]                                                 # (B, n, N) or (B, n, h, w)
        logp = probs_h.reshape(B, probs_h.shape[1], -1).clamp_min(1e-9).log()
        dist = (outputs[f"{name}_targets"] - truth[:, None]).square().sum(-1)              # (B, n, N)
        label = torch.exp(-dist / (2 * sigma ** 2)) * outputs[f"{name}_valid"].reshape(dist.shape).float()
        reachable = label.max(dim=1).values > 0.2
        label = label / label.sum(dim=1, keepdim=True).clamp_min(1e-9)
        mask = reachable & (targets["cell_static8"] if name == "fine" else targets["cell_static"])
        if straight is not None:
            mask = mask * straight[:, None]
        nll = -(label * logp).sum(dim=1)
        parts[name] = cell_mean(nll, mask) if reduction == "pair" \
            else (nll * mask.float()).sum() / mask.float().sum().clamp_min(1.0)

    total = sum(w[k] * parts[k] for k in parts)
    # (B, 1, 1, 1) against the (B, 1, H, W) mask: with three axes the batch would land on the channel axis and
    # broadcast the mask to (B, B, H, W) -- a 5 GiB tensor per step at batch 64 (same mean, but it caused an OOM).
    ego_mask = valid_ego * targets["has_ego_pixels"][:, None, None, None].float()
    has_ego = ego_mask.sum() > 0
    epe_ego = torch.where(has_ego, masked_mean(err_ego, ego_mask), torch.full((), float("nan"), device=err_ego.device))
    pred_best = outputs["ray_probs"].view(Bk, K, -1).argmax(dim=1)
    ray_acc = ((pred_best == dist2.argmin(dim=1)).float() * ray_mask.float()).sum() / ray_mask.float().sum().clamp_min(1.0)
    with torch.no_grad():
        # the cell the similarity points to for every valid cell of A: the accuracy of the coarse matcher itself, which the
        # loss does not show (a flat similarity can have a low loss and a confident one a high one)
        arg = outputs["coarse_similarity"].argmax(dim=2)
        err_c = torch.linalg.vector_norm(torch.gather(pts_b, 1, arg[..., None].expand(-1, -1, 2)) - targets["ego_target_cells"], dim=-1)
        cell_valid = targets["cell_valid"].float()
        coarse_denom = cell_valid.sum().clamp_min(1.0)
        coarse_acc16 = ((err_c < 16.0).float() * cell_valid).sum() / coarse_denom
        coarse_acc32 = ((err_c < 32.0).float() * cell_valid).sum() / coarse_denom
    metrics = {
        "epe_observed": masked_mean(err_obs, valid_obs).detach(),
        "epe_ego": epe_ego.detach(),
        "rot_err_deg": (rot_err_ref * valid_pose).sum().detach() / pose_denom,
        "dir_err_deg": (torch.rad2deg(torch.acos(F.cosine_similarity(outputs["translation"], t_gt, dim=1).clamp(-1.0, 1.0)))
                        * enough_baseline.float()).sum().detach() / enough_baseline.float().sum().clamp_min(1.0),
        "sampson_px": masked_mean(sampson_c, targets["cell_static"].float()).detach(),
        "h_err_px": masked_mean(err_h, targets["cell_static"].float()).detach(),
        "ray_acc": ray_acc.detach(),
        "coarse_acc16": coarse_acc16.detach(), "coarse_acc32": coarse_acc32.detach(),
        "gate": torch.maximum(outputs["H_confidence"], outputs["E_confidence"]).mean().detach(),
    }
    return {"total": total, "parts": {k: (v.detach() if detach_parts else v) for k, v in parts.items()}, "metrics": metrics}
