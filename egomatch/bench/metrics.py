"""Metrics shared by all EgoMatch benchmark runs (pose AUC, matching accuracy, homography accuracy)."""
from __future__ import annotations

import cv2
import numpy as np

cv2.setNumThreads(1)

_trapz = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------------------
# relative pose
# ---------------------------------------------------------------------------

def rotation_error_deg(R_gt, R_est):
    dR = np.asarray(R_gt).T @ np.asarray(R_est)
    return float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))


def translation_angle_deg(t_gt, t_est):
    """Angle between the translation directions (sign-free: the essential matrix does not fix the sign)."""
    t_gt, t_est = np.asarray(t_gt).ravel(), np.asarray(t_est).ravel()
    n1, n2 = np.linalg.norm(t_gt), np.linalg.norm(t_est)
    if n1 < 1e-12 or n2 < 1e-12:
        return 90.0
    return float(np.degrees(np.arccos(np.clip(abs(float(np.dot(t_gt, t_est))) / (n1 * n2), -1.0, 1.0))))


def estimate_pose_cv2(kpts0, kpts1, K0, K1, thresh_px=1.0, conf=0.99999):
    """OpenCV RANSAC protocol of LoFTR / SuperGlue / DKM: essential matrix on normalised coordinates (the pixel
    threshold is converted to normalised units by the mean focal length; recoverPose picks the cheirality)."""
    kpts0, kpts1 = np.asarray(kpts0, np.float64), np.asarray(kpts1, np.float64)
    if len(kpts0) < 5:
        return None

    def normalise(p, K):
        return (np.linalg.inv(K) @ np.c_[p, np.ones(len(p))].T).T[:, :2]
    k0n, k1n = normalise(kpts0, K0), normalise(kpts1, K1)
    f_mean = 0.25 * (K0[0, 0] + K0[1, 1] + K1[0, 0] + K1[1, 1])
    E, mask = cv2.findEssentialMat(k0n, k1n, np.eye(3), threshold=thresh_px / f_mean, prob=conf)
    if E is None or E.shape != (3, 3):
        return None
    best, best_n = None, 0
    for E_k in np.split(E, len(E) / 3):
        n, R, t, inliers = cv2.recoverPose(E_k, k0n, k1n, np.eye(3), 1e9, mask=mask.copy())
        if n > best_n:
            best_n, best = n, (R, t.ravel(), np.asarray(inliers).ravel() > 0)
    return best


def estimate_pose_poselib(kpts0, kpts1, K0, K1, thresh_px=1.0):
    """poselib protocol of RoMa / MUFM: max_epipolar_error = 1 px, max_reproj_error = 2 px; a pose with fewer than
    8 inliers is rejected explicitly (poselib ignores an unknown min_inliers option)."""
    import poselib
    kpts0, kpts1 = np.asarray(kpts0, np.float64), np.asarray(kpts1, np.float64)
    if len(kpts0) < 9:
        return None

    def cam(K):
        return {"model": "PINHOLE", "width": int(round(2 * K[0, 2] + 1)), "height": int(round(2 * K[1, 2] + 1)),
                "params": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]}
    try:
        pose, info = poselib.estimate_relative_pose(
            kpts0, kpts1, cam(K0), cam(K1),
            ransac_opt={"max_reproj_error": 2 * thresh_px, "max_epipolar_error": thresh_px, "max_iterations": 10000})
    except Exception:  # noqa: BLE001 -- poselib raises on degenerate input
        return None
    if pose is None or int(info.get("num_inliers", 0)) < 8:     # poselib has no min_inliers option: enforce it here
        return None
    return np.asarray(pose.R), np.asarray(pose.t).ravel(), np.asarray(info.pop("inliers", [])) > 0


def pose_errors(T_0to1, R, t):
    """(rotation error, translation-direction error) in degrees.  A pair without a baseline (pure rotation) has no
    translation direction, so its translation error -- and with it its pose error -- is its rotation error."""
    e_r = rotation_error_deg(T_0to1[:3, :3], R)
    e_t = translation_angle_deg(T_0to1[:3, 3], t)
    if np.linalg.norm(np.asarray(T_0to1)[:3, 3]) < 1e-9:
        e_t = e_r
    return e_r, e_t


def pose_from_matches(kpts0, kpts1, K0, K1, T_0to1, thresh_px=1.0, estimators=("poselib", "cv2"), raw=False):
    """Relative pose with every requested estimator (poselib = RoMa protocol, cv2 = LoFTR protocol, the latter
    is much slower on dense matchers); failures count as 90 degrees (the convention of the benchmark).
    ``raw`` also returns the poselib estimate itself (``est_R`` / ``est_t``) for tools/traj_bench.py."""
    if K0 is None or T_0to1 is None:
        return {}
    out = {}
    for name, fn in (("poselib", estimate_pose_poselib), ("cv2", estimate_pose_cv2)):
        if name not in estimators:
            continue
        est = None if len(kpts0) == 0 else fn(kpts0, kpts1, np.asarray(K0, np.float64), np.asarray(K1, np.float64), thresh_px)
        if est is None:
            out[f"rot_err_{name}"] = out[f"t_err_{name}"] = out[f"pose_err_{name}"] = 90.0
            out[f"inliers_{name}"] = 0
        else:
            R, t, inliers = est
            if raw and name == "poselib":
                out["est_R"] = np.asarray(R, float).tolist()
                out["est_t"] = np.asarray(t, float).reshape(-1).tolist()
            e_r, e_t = pose_errors(T_0to1, R, t)
            out[f"rot_err_{name}"], out[f"t_err_{name}"], out[f"pose_err_{name}"] = e_r, e_t, max(e_r, e_t)
            out[f"inliers_{name}"] = int(np.sum(inliers)) if inliers is not None else 0
    return out


def pose_auc(errors, thresholds=(5.0, 10.0, 20.0)):
    """Area under the recall / error curve (trapezoid), normalised by the threshold, in percent."""
    errors = np.asarray([e for e in errors if np.isfinite(e)], np.float64)
    if errors.size == 0:
        return {f"auc@{int(t)}": float("nan") for t in thresholds}
    errors = np.sort(errors)
    recall = np.arange(1, errors.size + 1) / errors.size
    errors, recall = np.r_[0.0, errors], np.r_[0.0, recall]
    out = {}
    for t in thresholds:
        last = np.searchsorted(errors, t, side="right")
        r, e = np.r_[recall[:last], recall[last - 1]], np.r_[errors[:last], t]
        out[f"auc@{t:g}"] = float(_trapz(r, x=e) / t * 100.0)
    return out


# ---------------------------------------------------------------------------
# matching accuracy against a dense ground-truth correspondence
# ---------------------------------------------------------------------------

def apply_homography(H, pts):
    p = np.asarray(H) @ np.c_[np.asarray(pts, np.float64), np.ones(len(pts))].T
    return (p[:2] / p[2:3]).T


def gt_correspondence(depth0, K0, K1, T_0to1, depth1=None, depth_tol=0.05, border=1):
    """(uv_1, reliable): where pixel (x, y) of image 0 lands in image 1, and where that is trustworthy
    (finite depth of image 0, inside image 1, and -- given depth1 -- consistent with image 1's own depth)."""
    depth0 = np.asarray(depth0, np.float64)
    h, w = depth0.shape
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    z = depth0
    valid = np.isfinite(z) & (z > 1e-9)
    zn = np.where(valid, z, 1.0)
    rays = np.stack([(gx - K0[0, 2]) / K0[0, 0], (gy - K0[1, 2]) / K0[1, 1], np.ones_like(gx)], -1)
    pts = rays * zn[..., None]
    R, t = np.asarray(T_0to1)[:3, :3], np.asarray(T_0to1)[:3, 3]
    p1 = pts @ R.T + t
    z1 = p1[..., 2]
    z1s = np.where(np.abs(z1) < 1e-12, 1e-12, z1)
    u = p1[..., 0] / z1s * K1[0, 0] + K1[0, 2]
    v = p1[..., 1] / z1s * K1[1, 1] + K1[1, 2]
    reliable = valid & (z1 > 1e-9) & (u >= border) & (u <= w - 1 - border) & (v >= border) & (v <= h - 1 - border)
    if depth1 is not None:
        d1 = np.asarray(depth1, np.float64)
        ui = np.clip(np.rint(u), 0, w - 1).astype(int)
        vi = np.clip(np.rint(v), 0, h - 1).astype(int)
        sampled = d1[vi, ui]
        reliable &= (sampled > 1e-9) & (np.abs(sampled - z1) <= depth_tol * np.maximum(z1, 1e-9))
    return np.stack([u, v], -1), reliable


def gt_correspondence_flow(flow, valid, border=1):
    """(uv_1, reliable) from a stored ground-truth flow (non-rigid scenes): where pixel (x, y) of image 0 is seen in
    image 1, trustworthy where ``valid`` says so and the target lies inside image 1."""
    flow = np.asarray(flow, np.float64)
    h, w = flow.shape[:2]
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    uv1 = np.stack([gx, gy], -1) + flow
    reliable = np.asarray(valid, bool) & (uv1[..., 0] >= border) & (uv1[..., 0] <= w - 1 - border) \
        & (uv1[..., 1] >= border) & (uv1[..., 1] <= h - 1 - border)
    return uv1, reliable


def gt_correspondence_homography(H_0to1, h, w, border=1):
    """(uv_1, reliable) of a planar pair: every pixel with a finite image inside image 1 is trustworthy."""
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    uv1 = apply_homography(H_0to1, np.stack([gx.ravel(), gy.ravel()], -1)).reshape(h, w, 2)
    finite = np.isfinite(uv1).all(-1)
    with np.errstate(invalid="ignore"):
        reliable = finite & (uv1[..., 0] >= border) & (uv1[..., 0] <= w - 1 - border) & (uv1[..., 1] >= border) & (uv1[..., 1] <= h - 1 - border)
    return uv1, reliable


def mma(kpts0, kpts1, uv1, reliable, thresholds=(1.0, 2.0, 3.0, 5.0)):
    """Mean matching accuracy: fraction of matches within a threshold of the true correspondence, over the
    matches whose source pixel has a trustworthy correspondence."""
    kpts0, kpts1 = np.asarray(kpts0, np.float64), np.asarray(kpts1, np.float64)
    if len(kpts0) == 0:
        return {f"mma@{t:g}": 0.0 for t in thresholds} | {"n_matches": 0, "n_eval": 0}
    h, w = reliable.shape
    x = np.clip(np.rint(kpts0[:, 0]), 0, w - 1).astype(int)
    y = np.clip(np.rint(kpts0[:, 1]), 0, h - 1).astype(int)
    inside = reliable[y, x] & (kpts0[:, 0] >= 0) & (kpts0[:, 0] < w) & (kpts0[:, 1] >= 0) & (kpts0[:, 1] < h)
    if inside.sum() == 0:
        return {f"mma@{t:g}": float("nan") for t in thresholds} | {"n_matches": int(len(kpts0)), "n_eval": 0}
    err = np.linalg.norm(kpts1[inside] - uv1[y[inside], x[inside]], axis=1)
    return {f"mma@{t:g}": float((err <= t).mean()) for t in thresholds} | {"n_matches": int(len(kpts0)), "n_eval": int(inside.sum())}


# ---------------------------------------------------------------------------
# homography
# ---------------------------------------------------------------------------

def estimate_homography(kpts0, kpts1, thresh_px=1.0, return_inliers=False):
    """MAGSAC homography (1 px); with ``return_inliers`` also the number of its inliers -- the quantity a selection
    between two matchings of a planar pair can compare (run_bench.py selection arms, the rotation search)."""
    if len(kpts0) < 4:
        return (None, 0) if return_inliers else None
    H, mask = cv2.findHomography(np.asarray(kpts0, np.float64), np.asarray(kpts1, np.float64), cv2.USAC_MAGSAC, thresh_px,
                                 maxIters=10000, confidence=0.99999)
    if H is None:
        return (None, 0) if return_inliers else None
    if return_inliers:
        return H, int(np.sum(mask)) if mask is not None else len(kpts0)
    return H


def homography_error(H_est, H_gt, h, w):
    """Mean symmetric corner transfer error (pixels) over the four image corners."""
    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0]])
    try:
        fwd = np.linalg.norm(apply_homography(H_est, corners) - apply_homography(H_gt, corners), axis=1)
        bwd = np.linalg.norm(apply_homography(np.linalg.inv(H_est), corners) - apply_homography(np.linalg.inv(H_gt), corners), axis=1)
    except np.linalg.LinAlgError:
        return float("inf")
    return float((fwd.mean() + bwd.mean()) / 2.0)


def homography_metrics(err, thresholds=(1.0, 2.0, 3.0), acc_bound=10.0):
    """Per-pair: correct at each threshold; ``h_acc`` = the error CDF at ``err`` (area under the CDF up to 10 px)."""
    if not np.isfinite(err):
        return {f"correct@{t:g}": 0.0 for t in thresholds} | {"h_acc": 0.0}
    out = {f"correct@{t:g}": float(err <= t) for t in thresholds}
    out["h_acc"] = float(max(0.0, 1.0 - err / acc_bound))
    return out
