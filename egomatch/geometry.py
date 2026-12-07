"""Geometry layer for EgoMatch: pose-depth ego-flow, covisibility, differentiable homography fitting and warping grids.

Conventions (used everywhere in EgoMatch):
  * A pixel is (u, v) = (x, y) in pixels, origin at the top-left corner, pixel centers at integer coordinates.
  * ``T_0to1 = [R | t]`` maps 3D points from camera A's frame to camera B's frame:  X_B = R @ X_A + t.
  * A homography ``H`` maps pixels of image A to pixels of image B:  p_B ~ H @ [p_A; 1].
  * Flow maps pixels of image A to pixels of image B:  p_B = p_A + flow(p_A).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.func import jacrev, vmap


# ---------------------------------------------------------------------------
# Pixels, projection, pose-depth flow
# ---------------------------------------------------------------------------

def pixel_grid(h: int, w: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """(H, W, 2) grid of pixel centers."""
    u = torch.arange(w, device=device, dtype=dtype)
    v = torch.arange(h, device=device, dtype=dtype)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    return torch.stack([uu, vv], dim=-1)


def project(points_cam: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Project camera-frame points (B, ..., 3) with intrinsics (B, 3, 3) -> (B, ..., 2)."""
    uv = torch.einsum("b...i,bki->b...k", points_cam.to(K.dtype), K[:, :2, :])
    z = points_cam[..., 2:3]
    z = torch.where(z.abs() < 1e-6, torch.full_like(z, 1e-6), z)
    return uv / z


def flow_from_pose_depth(depth: torch.Tensor, R: torch.Tensor, t: torch.Tensor, K: torch.Tensor, K_target=None):
    """Rigid camera flow of every pixel of image A.

    Args:
        depth: (B, H, W) metric (or scale-consistent) depth of image A; ``<= 0`` marks invalid pixels.
        R: (B, 3, 3), t: (B, 3), K: (B, 3, 3) intrinsics of A, ``K_target``: intrinsics of B (defaults to ``K``).
    Returns:
        flow (B, 2, H, W), points_b (B, H, W, 3), uv_b (B, H, W, 2).
    """
    B, H, W = depth.shape
    K_target = K if K_target is None else K_target
    pix = pixel_grid(H, W, depth.device, depth.dtype)
    rays = torch.cat([pix, torch.ones_like(pix[..., :1])], dim=-1)
    rays = torch.einsum("hwj,bkj->bhwk", rays, torch.linalg.inv(K))
    points_a = rays * depth[..., None]
    points_b = torch.einsum("bhwi,bji->bhwj", points_a, R) + t[:, None, None, :]
    uv_b = project(points_b, K_target)
    flow = (uv_b - pix).permute(0, 3, 1, 2)
    return flow, points_b, uv_b


def covisibility(points_b: torch.Tensor, uv_b: torch.Tensor, depth_b: torch.Tensor,
                 depth_tol: float = 0.05, border: int = 0, check_depth: torch.Tensor | None = None) -> torch.Tensor:
    """True where a pixel of A stays visible in B: inside the image and its depth agrees with B's depth map.

    Args:
        points_b: (B, H, W, 3) 3D position in B's frame, uv_b: (B, H, W, 2) its projection.
        depth_b: (B, Hb, Wb) depth of image B (0 = invalid). ``depth_tol`` is a relative tolerance,
        ``border`` an optional margin (pixels) kept out of B's border.
        check_depth: optional (B, 1, 1) bool; where False only the in-frame test is done (sources that ship
        their own visibility ground truth, or no depth for image B).
    """
    hb, wb = depth_b.shape[-2:]
    u, v = uv_b[..., 0], uv_b[..., 1]
    # The 1e-3 px tolerance absorbs the floating-point error of the projection (e.g. 239.00002 for the last row).
    eps = 1e-3
    inside = (u >= border - eps) & (u <= wb - 1 - border + eps) & (v >= border - eps) & (v <= hb - 1 - border + eps)
    gx = (2.0 * u + 1.0) / wb - 1.0
    gy = (2.0 * v + 1.0) / hb - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    sampled = F.grid_sample(depth_b[:, None].to(grid.dtype), grid, mode="nearest", align_corners=False)[:, 0]
    rel = (points_b[..., 2] - sampled).abs() / sampled.clamp_min(1e-4)
    consistent = (sampled > 1e-4) & (points_b[..., 2] > 1e-4) & (rel < depth_tol)
    if check_depth is not None:
        consistent = torch.where(check_depth, consistent, points_b[..., 2] > 1e-4)
    return inside & consistent


# ---------------------------------------------------------------------------
# Homographies
# ---------------------------------------------------------------------------

def transform_pts(H: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Apply homographies (B, 3, 3) to points (B, N, 2) -> (B, N, 2)."""
    hom = torch.cat([pts, torch.ones_like(pts[..., :1])], dim=-1)
    q = torch.einsum("bij,bnj->bni", H.to(pts.dtype), hom)
    z = q[..., 2:3]
    z = torch.where(z.abs() < 1e-9, torch.full_like(z, 1e-9), z)
    return q[..., :2] / z


def H_from_RK(R: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Depth-free rotation homography K R K^-1 (pure rotation is exactly homographic at any distance)."""
    return K @ R.to(K.dtype) @ torch.linalg.inv(K)


def H_from_similarity(scale: torch.Tensor, angle_deg: torch.Tensor, tx: torch.Tensor, ty: torch.Tensor) -> torch.Tensor:
    """2D similarity (scale, in-plane rotation, translation) as a homography. All inputs (B,)."""
    a = torch.deg2rad(angle_deg)
    cos, sin = torch.cos(a), torch.sin(a)
    H = torch.zeros(len(scale), 3, 3, device=scale.device, dtype=torch.float32)
    H[:, 0, 0] = scale * cos
    H[:, 0, 1] = -scale * sin
    H[:, 1, 0] = scale * sin
    H[:, 1, 1] = scale * cos
    H[:, 0, 2] = tx
    H[:, 1, 2] = ty
    H[:, 2, 2] = 1.0
    return H


def rotation_about_pixel(R_cam: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Pixel-space homography of a camera rotation ``R_cam``: a 3D point with pixel p in the old camera
    has pixel H p in the new camera (same intrinsics)."""
    return H_from_RK(R_cam, K)


def pixel_center_map(scale: float) -> torch.Tensor:
    """Affine map from full-resolution pixel coordinates to the pixel-center coordinates of a feature map
    with stride ``1/scale`` (e.g. 1/8 -> ``scale=0.125``): center of feature cell k sits at pixel k/s + (1-s)/(2s).
    Bilinear sampling with ``align_corners=False`` uses exactly these coordinates."""
    return torch.tensor([[scale, 0.0, (0.5 * scale - 0.5)], [0.0, scale, (0.5 * scale - 0.5)], [0.0, 0.0, 1.0]])


def rescale_homography(H: torch.Tensor, stride: int) -> torch.Tensor:
    """Express a full-resolution homography in the pixel-center coordinates of a ``stride``-times downsampled map."""
    A = pixel_center_map(1.0 / stride).to(H.device, H.dtype)
    return A @ H.to(H.dtype) @ torch.linalg.inv(A)


def cell_centers(h_s: int, w_s: int, stride: int, device=None) -> torch.Tensor:
    """(h_s, w_s, 2) full-resolution pixel coordinates of the centers of a ``stride``-times downsampled grid."""
    u = (torch.arange(w_s, device=device, dtype=torch.float32) + 0.5) * stride - 0.5
    v = (torch.arange(h_s, device=device, dtype=torch.float32) + 0.5) * stride - 0.5
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    return torch.stack([uu, vv], dim=-1)


def rescale_intrinsics(K: torch.Tensor, stride: int) -> torch.Tensor:
    """Intrinsics that project into the pixel-center coordinates of a ``stride``-times downsampled image:
    p_s ~ A p_full with p_full ~ K x_n, hence K_s = A K."""
    A = pixel_center_map(1.0 / stride).to(K.device, K.dtype)
    return A @ K.to(K.dtype)


def grid_to_sample(H: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Sampling grid (B, H, W, 2) in [-1, 1] such that ``grid_sample(img_B, grid)`` puts img_B in A's frame,
    i.e. output(p_A) = img_B(H p_A). Use with ``align_corners=False``."""
    B = H.shape[0]
    pix = pixel_grid(h, w, H.device, H.dtype)
    q = transform_pts(H, pix.flatten(0, 1)[None].expand(B, -1, -1)).view(B, h, w, 2)
    gx = (2.0 * q[..., 0] + 1.0) / w - 1.0
    gy = (2.0 * q[..., 1] + 1.0) / h - 1.0
    return torch.stack([gx, gy], dim=-1)


def decompose_rotation(H: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Rotation matrix of a homography that is (approximately) K R K^-1."""
    H = H.to(K.dtype)
    sign = torch.where(torch.linalg.det(H) < 0, -1.0, 1.0)
    M = torch.linalg.inv(K) @ (H * sign[:, None, None]) @ K
    r1 = F.normalize(M[..., :, 0], dim=-1)
    r2 = F.normalize(M[..., :, 1], dim=-1)
    R = torch.stack([r1, r2, torch.cross(r1, r2, dim=-1)], dim=-1)
    return project_so3(R)


def project_so3(M: torch.Tensor) -> torch.Tensor:
    """Nearest rotation matrix in Frobenius norm."""
    U, _, Vh = torch.linalg.svd(M.to(torch.float32))
    S = torch.zeros_like(M)
    S[..., 0, 0] = 1.0
    S[..., 1, 1] = 1.0
    S[..., 2, 2] = torch.where(torch.linalg.det(U @ Vh) < 0, -1.0, 1.0)
    return U @ S @ Vh


def rotation_error_deg(R_a: torch.Tensor, R_b: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    """(B,) geodesic angle between two rotations.  ``margin`` keeps the cosine away from +-1 where the derivative of
    arccos is infinite (use it for losses; metrics take the exact value)."""
    return rotvec_angle_deg(R_a.transpose(-1, -2) @ R_b, margin)


def rotvec_angle_deg(R: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    cos = ((torch.diagonal(R, dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0 + margin, 1.0 - margin)
    return torch.rad2deg(torch.arccos(cos))


# ---------------------------------------------------------------------------
# Differentiable weighted homography fit
# ---------------------------------------------------------------------------

def _similarity_normalize(pts: torch.Tensor, w: torch.Tensor):
    """Weighted Hartley normalization: centroid at the origin, RMS radius sqrt(2). Returns points and T."""
    w_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
    centroid = (w[..., None] * pts).sum(dim=1, keepdim=True) / w_sum[..., None]
    # clamp before the square root: sqrt'(0) is infinite and 0 * inf = NaN in the backward pass
    radius = ((w * (pts - centroid).square().sum(-1)).sum(dim=1, keepdim=True) / w_sum).clamp_min(1e-12).sqrt()
    scale = math.sqrt(2.0) / radius
    T = torch.zeros(pts.shape[0], 3, 3, device=pts.device, dtype=pts.dtype)
    T[:, 0, 0] = scale[:, 0]
    T[:, 1, 1] = scale[:, 0]
    # (B, 1) * (B,) broadcasts to (B, B) and silently used sample 0's centroid for the whole batch.
    T[:, 0, 2] = (-scale * centroid[:, :, 0])[:, 0]
    T[:, 1, 2] = (-scale * centroid[:, :, 1])[:, 0]
    T[:, 2, 2] = 1.0
    return (pts - centroid) * scale[..., None], T


def _dlt(pts0: torch.Tensor, pts1: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    x, y = pts0.unbind(-1)
    u, v = pts1.unbind(-1)
    o = torch.zeros_like(x)
    one = torch.ones_like(x)
    row0 = torch.stack([x, y, one, o, o, o, -u * x, -u * y, -u], dim=-1)
    row1 = torch.stack([o, o, o, x, y, one, -v * x, -v * y, -v], dim=-1)
    A = torch.stack([row0, row1], dim=2).flatten(1, 2)                      # (B, 2N, 9)
    weight = w.sqrt().repeat_interleave(2, dim=1)[..., None]
    _, _, Vh = torch.linalg.svd(A * weight, full_matrices=False)
    return Vh[:, -1, :].view(-1, 3, 3)


def _safe_inv3(M: torch.Tensor) -> torch.Tensor:
    """Inverse of (..., 3, 3) matrices through the adjugate; never raises (the determinant is floored)."""
    a, b, c = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2]
    d, e, f = M[..., 1, 0], M[..., 1, 1], M[..., 1, 2]
    g, h, i = M[..., 2, 0], M[..., 2, 1], M[..., 2, 2]
    A, B, C = e * i - f * h, -(d * i - f * g), d * h - e * g
    det = a * A + b * B + c * C
    # No new_tensor here: this function also runs under torch.func transforms (vmap / jacrev).
    det = torch.where(det.abs() < 1e-9, torch.where(det >= 0, det * 0.0 + 1e-9, det * 0.0 - 1e-9), det)
    adjugate = torch.stack([
        torch.stack([A, -(b * i - c * h), b * f - c * e], dim=-1),
        torch.stack([B, a * i - c * g, -(a * f - c * d)], dim=-1),
        torch.stack([C, -(a * h - b * g), a * e - b * d], dim=-1),
    ], dim=-2)
    return adjugate / det[..., None, None]


def _symmetric_residual(h: torch.Tensor, pts0: torch.Tensor, pts1: torch.Tensor):
    H = h.view(3, 3)
    forward = (transform_pts(H[None], pts0[None])[0] - pts1).flatten()
    backward = (transform_pts(_safe_inv3(H)[None], pts1[None])[0] - pts0).flatten()
    residual = torch.cat([forward, backward])
    return residual, residual


_JAC_RESIDUAL = vmap(jacrev(_symmetric_residual, argnums=0, has_aux=True))   # reference of the unit test


def _transfer_jacobian(H: torch.Tensor, hom: torch.Tensor) -> torch.Tensor:
    """(B, N, 2, 9) Jacobian of the transferred point ``H p ~ (u, v)`` w.r.t. the nine entries of ``H`` (row major)."""
    q = torch.einsum("bij,bnj->bni", H.to(torch.float32), hom)
    z = q[..., 2:3]
    z = torch.where(z.abs() < 1e-9, torch.full_like(z, 1e-9), z)
    u, v = q[..., 0:1] / z, q[..., 1:2] / z
    x, y, inv = hom[..., 0:1], hom[..., 1:2], 1.0 / z
    zero = torch.zeros_like(u)
    row_u = torch.cat([x * inv, y * inv, inv, zero, zero, zero, -u * x * inv, -u * y * inv, -u * inv], -1)
    row_v = torch.cat([zero, zero, zero, x * inv, y * inv, inv, -v * x * inv, -v * y * inv, -v * inv], -1)
    return torch.stack([row_u, row_v], dim=2)


def _symmetric_jacobian(h: torch.Tensor, pts0: torch.Tensor, pts1: torch.Tensor):
    """Closed-form Jacobian (B, 4N, 9) of :func:`_symmetric_residual` w.r.t. ``h`` and the residual itself (B, 4N).
    Forward transfer: :func:`_transfer_jacobian`.  Backward transfer: the same with ``H^-1``, chained with
    ``d H^-1 / d h_k = -H^-1 E_k H^-1``.  Replaces ``vmap(jacrev)`` (same numbers, a fraction of the cost)."""
    B, N, _ = pts0.shape
    H = h.view(B, 3, 3).to(torch.float32)
    Hinv = _safe_inv3(H)
    hom0 = torch.cat([pts0, torch.ones_like(pts0[..., :1])], -1).to(torch.float32)
    hom1 = torch.cat([pts1, torch.ones_like(pts1[..., :1])], -1).to(torch.float32)
    qf = torch.einsum("bij,bnj->bni", H, hom0)
    qb = torch.einsum("bij,bnj->bni", Hinv, hom1)
    qf = qf / torch.where(qf[..., 2:3].abs() < 1e-9, torch.full_like(qf[..., 2:3], 1e-9), qf[..., 2:3])
    qb = qb / torch.where(qb[..., 2:3].abs() < 1e-9, torch.full_like(qb[..., 2:3], 1e-9), qb[..., 2:3])
    jac_forward = _transfer_jacobian(H, hom0).reshape(B, 2 * N, 9)
    jac_backward = _transfer_jacobian(Hinv, hom1).reshape(B, 2 * N, 9) @ _inverse_derivative(Hinv)
    residual = torch.cat([(qf[..., :2] - pts1.to(torch.float32)), (qb[..., :2] - pts0.to(torch.float32))], 1).flatten(1)
    return torch.cat([jac_forward, jac_backward], 1), residual


def _inverse_derivative(Hinv: torch.Tensor) -> torch.Tensor:
    """(B, 9, 9) with ``[3a + b, 3r + c] = d (H^-1)_{ab} / d H_{rc} = -(H^-1)_{ar} (H^-1)_{cb}``."""
    d = -torch.einsum("mar,mcb->marcb", Hinv, Hinv)          # (B, a, r, c, b)
    B = Hinv.shape[0]
    return d.permute(0, 1, 4, 2, 3).reshape(B, 9, 9)


def fit_homography(pts0: torch.Tensor, pts1: torch.Tensor, w: torch.Tensor | None = None,
                   iters: int = 3, damping: float = 1e-3, return_stats: bool = False, max_step: float = 0.3):
    """Weighted homography from putative correspondences.

    A detached, Hartley-normalized weighted DLT gives the initialization; ``iters`` Levenberg-Marquardt
    steps on the symmetric transfer error follow and carry the gradient. Everything runs in the normalized
    coordinates of both images (centroid at the origin, RMS radius sqrt(2)), where the homography denominator
    is O(1): in raw pixels a unit-norm gauge made the Gauss-Newton steps ill conditioned and blew up the
    gradients by several orders of magnitude. This is the geometric fitting layer of the coarse ego decoupler,
    so it must stay well behaved when many putative matches are wrong: bad matches simply get a small weight,
    a degenerate DLT solution starts from the identity instead, and steps are limited to ``max_step``.

    Args:
        pts0, pts1: (B, N, 2) pixel coordinates. w: (B, N) non-negative confidence in [0, 1].
    Returns:
        (B, 3, 3) homographies (pixel coordinates, ``H[2, 2]`` may have any sign).
        With ``return_stats`` also a dict with the first-order covariance of the normalized parameters
        (B, 9, 9), the residual variance (B,) and the normalizations ``T0`` of image A and ``scale1`` of image B.
    """
    B, N, _ = pts0.shape
    pts0 = torch.nan_to_num(pts0.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pts1 = torch.nan_to_num(pts1.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    w = torch.ones(B, N, device=pts0.device) if w is None else torch.nan_to_num(w.to(pts0.device).to(torch.float32))
    w = torch.where(torch.isfinite(w) & (w > 0), w, torch.zeros_like(w))
    p0n, T0 = _similarity_normalize(pts0, w)
    p1n, T1 = _similarity_normalize(pts1, w)
    with torch.no_grad():
        Hd = _dlt(p0n, p1n, w)
        h_dlt = F.normalize(Hd.flatten(1, 2), dim=1)
        h_identity = F.normalize(torch.linalg.inv(T1) @ T0, dim=(1, 2)).flatten(1, 2)        # identity in pixels
        usable = torch.isfinite(h_dlt).all(dim=1) & (torch.linalg.det(Hd).abs() > 1e-9)
        h = torch.where(usable[:, None], h_dlt, h_identity)                     # (B, 9), normalized coordinates
    wr = torch.cat([w.repeat_interleave(2, dim=1), w.repeat_interleave(2, dim=1)], dim=1)
    sqrtw = wr.sqrt()[..., None]
    eye = torch.eye(9, device=pts0.device)[None]
    for _ in range(iters):
        jac, residual = _symmetric_jacobian(h, p0n, p1n)
        Jw = jac * sqrtw
        A = Jw.transpose(1, 2) @ Jw
        mu = damping * (torch.diagonal(A, dim1=1, dim2=2).sum(-1) / 9.0) + 1e-6
        g = (Jw.transpose(1, 2) @ (residual * sqrtw[..., 0])[..., None])[..., 0]
        step = torch.linalg.solve(A + mu[:, None, None] * eye, g[..., None])[..., 0]
        step = step * (max_step / step.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        h = F.normalize(h - step, dim=1)
    H = torch.linalg.inv(T1) @ h.view(B, 3, 3) @ T0
    H = H * torch.where(H[:, 2:3, 2:3] < 0, -1.0, 1.0)                     # fix the arbitrary sign
    if not return_stats:
        return H
    with torch.no_grad():
        jac, residual = _symmetric_jacobian(h, p0n, p1n)
        Jw = jac * sqrtw
        # The unit-norm gauge leaves one null direction, hence the pseudo-inverse.
        cov = torch.linalg.pinv(Jw.transpose(1, 2) @ Jw + 1e-6 * eye, hermitian=True, rcond=1e-6)
        sigma2 = ((residual.square() * sqrtw[..., 0]).sum(1) / wr.sum(1).clamp_min(1.0)).clamp(1e-6, 1e4)
    return H, {"Hn": h.detach(), "cov": cov, "sigma2": sigma2, "T0": T0, "scale1": T1[:, 0, 0]}


def homography_confidence(H: torch.Tensor, pts0: torch.Tensor, pts1: torch.Tensor, w: torch.Tensor,
                          inlier_px: float = 4.0) -> torch.Tensor:
    """(B,) weighted inlier ratio of a homography on the putative matches it was fitted to.
    A low ratio means the pair has no single dominant rigid warp (e.g. mostly dynamic, or failed association)."""
    err = torch.linalg.vector_norm(transform_pts(H, pts0) - pts1, dim=-1)
    return ((err < inlier_px).to(w.dtype) * w).sum(1) / w.sum(1).clamp_min(1e-6)


def homography_is_well_behaved(H: torch.Tensor, h_img: int, w_img: int) -> torch.Tensor:
    """(B,) True if the homography maps the whole image to a finite region without folding through infinity:
    the four corners, the center and the corner midpoints must keep the sign of the center's denominator."""
    pts = torch.tensor([[0.0, 0.0], [w_img - 1.0, 0.0], [w_img - 1.0, h_img - 1.0], [0.0, h_img - 1.0],
                        [w_img / 2, h_img / 2], [w_img / 2, 0.0], [w_img / 2, h_img - 1.0],
                        [0.0, h_img / 2], [w_img - 1.0, h_img / 2]], device=H.device)
    pts = pts[None].expand(H.shape[0], -1, -1)
    q = transform_pts(H, pts)
    den = torch.einsum("bij,bnj->bni", H.to(torch.float32), torch.cat([pts, torch.ones_like(pts[..., :1])], -1))[..., 2]
    center = den[:, 4:5]
    finite = torch.isfinite(q).all(dim=(1, 2))
    inside = (q[..., 0].abs() < 8.0 * w_img) & (q[..., 1].abs() < 8.0 * h_img)
    return finite & (den * center > 0).all(dim=1) & inside.all(dim=1)


def homography_uncertainty(stats: dict, h_img: int, w_img: int) -> torch.Tensor:
    """First-order predictive variance (pixels^2) of a fitted homography at every pixel of an (h_img, w_img) image.

    Args:
        stats: the second output of :func:`fit_homography` with ``return_stats=True``.
    Returns:
        (B, h_img, w_img) map: how much the coarse warp can be trusted at each location (per axis).
    """
    cov, sigma2, T0, scale1 = stats["cov"], stats["sigma2"], stats["T0"], stats["scale1"]
    B = cov.shape[0]
    h = stats["Hn"].to(torch.float32)[:, None, :]                               # (B, 1, 9), normalized coordinates
    pix = pixel_grid(h_img, w_img, cov.device).flatten(0, 1)[None]
    p0n = transform_pts(T0.to(torch.float32), pix)                               # (B, HW, 2)
    x, y = p0n[..., 0], p0n[..., 1]
    den = h[..., 6] * x + h[..., 7] * y + h[..., 8]
    den = torch.where(den.abs() < 1e-9, torch.full_like(den, 1e-9), den)
    num_u = h[..., 0] * x + h[..., 1] * y + h[..., 2]
    num_v = h[..., 3] * x + h[..., 4] * y + h[..., 5]
    qu, qv = num_u / den, num_v / den
    zero = torch.zeros_like(qu)
    one = torch.ones_like(qu)
    J_u = torch.stack([x, y, one, zero, zero, zero, -qu * x, -qu * y, -qu], -1) / den[..., None]
    J_v = torch.stack([zero, zero, zero, x, y, one, -qv * x, -qv * y, -qv], -1) / den[..., None]
    J = torch.stack([J_u, J_v], dim=2)                                        # (B, HW, 2, 9)
    var = torch.einsum("bnki,bij,bnkj->bn", J, cov, J)
    return (0.5 * var * sigma2[:, None]).view(B, h_img, w_img).clamp(0.0, 1e6) / (scale1[:, None, None] ** 2)


# ---------------------------------------------------------------------------
# Matching-native depth-free two-view geometry (SO(3), E/F, Sampson LM, epipolar rays)
# ---------------------------------------------------------------------------

def skew(v: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3, 3) skew-symmetric matrix [v]_x."""
    vx, vy, vz = v.unbind(-1)
    o = torch.zeros_like(vx)
    return torch.stack([
        torch.stack([o, -vz, vy], dim=-1),
        torch.stack([vz, o, -vx], dim=-1),
        torch.stack([-vy, vx, o], dim=-1),
    ], dim=-2)


def rot6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Continuous 6D rotation representation (Zhou et al., CVPR 2019): (..., 6) -> (..., 3, 3) in SO(3)."""
    a1 = F.normalize(d6[..., 0:3], dim=-1, eps=1e-6)
    a2 = d6[..., 3:6] - (a1 * d6[..., 3:6]).sum(dim=-1, keepdim=True) * a1
    a2 = F.normalize(a2, dim=-1, eps=1e-6)
    a3 = torch.cross(a1, a2, dim=-1)
    return torch.stack([a1, a2, a3], dim=-1)


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Rodrigues exponential map: (..., 3) axis-angle -> (..., 3, 3) rotation matrix."""
    theta2 = (omega * omega).sum(dim=-1, keepdim=True)
    theta = (theta2 + 1e-12).sqrt()
    small = theta < 1e-4
    A = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / theta2.clamp_min(1e-12))
    K = skew(omega)
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(K)
    return eye + A[..., None] * K + B[..., None] * (K @ K)


def tangent_basis_s2(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthonormal tangent basis (b1, b2) to unit sphere S^2 at unit vector ``u`` (..., 3)."""
    u = F.normalize(u, dim=-1, eps=1e-6)
    ref_x = torch.zeros_like(u)
    ref_x[..., 0] = 1.0
    ref_y = torch.zeros_like(u)
    ref_y[..., 1] = 1.0
    ref = torch.where(u[..., 0:1].abs() < 0.9, ref_x, ref_y)
    b1 = F.normalize(torch.cross(u, ref, dim=-1), dim=-1, eps=1e-6)
    b2 = torch.cross(u, b1, dim=-1)
    return b1, b2


def essential_from_Ru(R: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Essential matrix E = [u]_x R from rotation R (..., 3, 3) and unit translation direction u (..., 3)."""
    u = F.normalize(u, dim=-1, eps=1e-6)
    return skew(u) @ R


def fundamental_from_E(E: torch.Tensor, K0: torch.Tensor, K1: torch.Tensor | None = None) -> torch.Tensor:
    """Fundamental matrix F = K1^-T E K0^-1 mapping homogeneous pixels of A to epipolar lines in B."""
    K1 = K0 if K1 is None else K1
    return torch.linalg.inv(K1).transpose(-1, -2) @ E.to(K0.dtype) @ torch.linalg.inv(K0)


def sampson_distance(Fmat: torch.Tensor, pts0: torch.Tensor, pts1: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Signed first-order geometric (Sampson) epipolar distance in pixels: (B, N)."""
    p0 = torch.cat([pts0, torch.ones_like(pts0[..., :1])], dim=-1).to(torch.float32)
    p1 = torch.cat([pts1, torch.ones_like(pts1[..., :1])], dim=-1).to(torch.float32)
    Fmat = Fmat.to(torch.float32)
    Fp0 = torch.einsum("bij,bnj->bni", Fmat, p0)
    Ftp1 = torch.einsum("bji,bnj->bni", Fmat, p1)
    num = (p1 * Fp0).sum(dim=-1)
    den = (Fp0[..., 0].square() + Fp0[..., 1].square() + Ftp1[..., 0].square() + Ftp1[..., 1].square() + eps).sqrt()
    return num / den


def _sampson_ray_residual(delta: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor,
                          R0: torch.Tensor, u0: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor):
    """Sampson residual in normalized camera coordinates for 5-DoF tangent step ``delta = (omega, phi)``."""
    R = so3_exp(delta[:3]) @ R0
    u = F.normalize(u0 + delta[3] * b1 + delta[4] * b2, dim=-1, eps=1e-6)
    E = skew(u) @ R
    Ex0 = x0 @ E.T
    Etx1 = x1 @ E
    num = (x1 * Ex0).sum(dim=-1)
    den = (Ex0[:, 0].square() + Ex0[:, 1].square() + Etx1[:, 0].square() + Etx1[:, 1].square() + 1e-8).sqrt()
    r = num / den
    return r, r


_JAC_SAMPSON = vmap(jacrev(_sampson_ray_residual, argnums=0, has_aux=True))   # reference of the unit test


def _sampson_jacobian(x0: torch.Tensor, x1: torch.Tensor, R: torch.Tensor, u: torch.Tensor,
                      b1: torch.Tensor, b2: torch.Tensor):
    """Closed-form Jacobian (B, N, 5) of the Sampson residual of :func:`_sampson_ray_residual` at ``delta = 0``, and
    the residual itself (B, N).  With ``G_k = dE/d delta_k`` (``[u]_x [e_k]_x R`` for the three rotation tangents and
    ``[b_k]_x R`` for the two tangents of ``u``, which are orthogonal to ``u``): ``dr = (d num - r d den) / den``.
    It replaces ``vmap(jacrev)`` in the solver -- the same numbers at a fraction of the cost, which matters because
    the solver runs 88 seeds x several Levenberg-Marquardt steps in front of every match."""
    M, N, _ = x0.shape
    basis = torch.eye(3, device=x0.device, dtype=torch.float32)
    E = skew(u) @ R                                                                 # (M, 3, 3)
    G = torch.cat([skew(u)[:, None] @ skew(basis)[None] @ R[:, None],                # (M, 3, 3, 3)
                   skew(torch.stack([b1, b2], dim=1)) @ R[:, None]], dim=1)          # (M, 5, 3, 3)
    a = torch.einsum("mij,mnj->mni", E, x0)                                          # (M, N, 3)  E x0
    c = torch.einsum("mji,mnj->mni", E, x1)                                          # (M, N, 3)  E^T x1
    den = (a[..., :2].square().sum(-1) + c[..., :2].square().sum(-1) + 1e-8).sqrt()  # (M, N)
    num = (x1 * a).sum(-1)
    res = num / den
    d_num = torch.einsum("mni,mkij,mnj->mnk", x1, G, x0)                             # (M, N, 5)  x1^T G_k x0
    d_a = torch.einsum("mkij,mnj->mnki", G, x0)                                      # (M, N, 5, 3)
    d_c = torch.einsum("mkji,mnj->mnki", G, x1)
    d_den = ((a[..., None, :2] * d_a[..., :2]).sum(-1) + (c[..., None, :2] * d_c[..., :2]).sum(-1)) / den[..., None]
    return (d_num - res[..., None] * d_den) / den[..., None], res


def refine_essential_sampson(pts0: torch.Tensor, pts1: torch.Tensor, w: torch.Tensor,
                             K0: torch.Tensor, K1: torch.Tensor | None,
                             R_init: torch.Tensor, u_init: torch.Tensor,
                             iters: int = 3, damping: float = 1e-2, inlier_px: float = 4.0):
    """Differentiable depth-free 5-DoF Sampson-error Levenberg-Marquardt solver on SE(3)/R+ (R in SO(3), u in S^2).

    Unlike a depth-dependent pose solver, this uses only two-view epipolar geometry: it works across arbitrary
    depth scales and never requires monocular depth estimation. Damping around ``(R_init, u_init)`` keeps it
    well-conditioned even under pure rotation (where the epipole is unobservable).

    Returns:
        R (B, 3, 3), u (B, 3), E (B, 3, 3), Fmat (B, 3, 3), stats dict (``cov5``, ``sampson_var``, ``inlier_ratio``).
    """
    K1 = K0 if K1 is None else K1
    B, N, _ = pts0.shape
    pts0 = torch.nan_to_num(pts0.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pts1 = torch.nan_to_num(pts1.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    K0, K1 = K0.to(torch.float32), K1.to(torch.float32)
    w = torch.where(torch.isfinite(w), w.to(torch.float32), torch.zeros_like(w, dtype=torch.float32)).clamp_min(1e-5)
    p0 = torch.cat([pts0, torch.ones_like(pts0[..., :1])], dim=-1)
    p1 = torch.cat([pts1, torch.ones_like(pts1[..., :1])], dim=-1)
    x0 = torch.einsum("bij,bnj->bni", torch.linalg.inv(K0), p0)
    x1 = torch.einsum("bij,bnj->bni", torch.linalg.inv(K1), p1)

    R = R_init.to(torch.float32)
    u = F.normalize(u_init.to(torch.float32), dim=-1, eps=1e-6)
    eye5 = torch.eye(5, device=pts0.device, dtype=torch.float32)[None]
    # Focal scale converts normalized-ray residuals into approximate pixels for Cauchy robust weighting.
    focal = 0.5 * (K0[:, 0, 0] + K0[:, 1, 1]).clamp_min(1.0)
    huber_rad = (inlier_px / focal)[:, None]

    for _ in range(iters):
        b1, b2 = tangent_basis_s2(u)
        jac, res = _sampson_jacobian(x0, x1, R, u, b1, b2)                      # jac: (B, N, 5), res: (B, N)
        jac = jac.detach()                                                   # Gauss-Newton: no second-order terms
        with torch.no_grad():
            robust_w = w / (1.0 + (res.detach() / huber_rad.clamp_min(1e-4)).square())
        sqrtw = robust_w.sqrt()
        Jw = jac * sqrtw[..., None]
        A = Jw.transpose(1, 2) @ Jw
        diag_mean = torch.diagonal(A, dim1=1, dim2=2).sum(-1) / 5.0
        mu = damping * diag_mean.clamp_min(1e-4) + 1e-4
        g = (Jw.transpose(1, 2) @ (res * sqrtw)[..., None])[..., 0]
        step = torch.linalg.solve(A + mu[:, None, None] * eye5, g[..., None])[..., 0]
        step_rot = step[:, :3].clamp(-0.25, 0.25)
        step_u = step[:, 3:5].clamp(-0.25, 0.25)
        R = so3_exp(-step_rot) @ R
        u = F.normalize(u - step_u[:, 0:1] * b1 - step_u[:, 1:2] * b2, dim=-1, eps=1e-6)

    E = essential_from_Ru(R, u)
    Fmat = fundamental_from_E(E, K0, K1)
    with torch.no_grad():
        b1, b2 = tangent_basis_s2(u)
        jac, res = _sampson_jacobian(x0, x1, R, u, b1, b2)
        robust_w = w / (1.0 + (res / huber_rad.clamp_min(1e-4)).square())
        Jw = jac * robust_w.sqrt()[..., None]
        normal = Jw.transpose(1, 2) @ Jw + 1e-5 * eye5
        sampson_px = sampson_distance(Fmat, pts0, pts1).abs()
        sampson_var = ((res.square() * robust_w).sum(1) / robust_w.sum(1).clamp_min(1e-6)).clamp(1e-8, 1.0)
        cov5 = torch.linalg.pinv(normal, hermitian=True, rcond=1e-6) * sampson_var[:, None, None]
        inlier_ratio = ((sampson_px < inlier_px).to(w.dtype) * w).sum(1) / w.sum(1).clamp_min(1e-6)
    return R, u, E, Fmat, {"cov5": cov5, "sampson_var": sampson_var, "inlier_ratio": inlier_ratio}


def epipolar_ray_targets(pts_a: torch.Tensor, H_inf: torch.Tensor, epipole_b: torch.Tensor,
                         parallax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Project pixels ``pts_a`` (B, N, 2) along their exact epipolar rays for ``M`` parallax hypotheses:
        q_m ~ H_inf @ [p_a; 1] + rho_m * e_b
    where ``H_inf = K_B R K_A^-1``, ``e_b = K_B u`` (unit translation direction), and ``parallax`` is either
    (B, M) -- shared by all pixels -- or (B, M, N) -- one value per pixel (``rho = baseline / depth``).

    Returns:
        targets: (B, M, N, 2) pixel coordinates in image B.
        valid_z: (B, M, N) bool mask where the homogeneous depth coordinate stays positive.
    """
    hom = torch.cat([pts_a, torch.ones_like(pts_a[..., :1])], dim=-1).to(torch.float32)
    base = torch.einsum("bij,bnj->bni", H_inf.to(torch.float32), hom)       # (B, N, 3)
    # Normalize each ray so rho is expressed in consistent focal-length units (Z_inf = 1).
    base_z = base[..., 2:3]
    base_norm = base / torch.where(base_z.abs() < 1e-6, torch.ones_like(base_z), base_z)
    par = parallax.to(torch.float32)
    par = par[:, :, None] if par.dim() == 2 else par                         # (B, M, 1) or (B, M, N)
    shift = par[..., None] * epipole_b[:, None, None, :].to(torch.float32)   # (B, M, N, 3)
    q_hom = base_norm[:, None, :, :] + shift                                # (B, M, N, 3)
    z = q_hom[..., 2]
    valid_z = z > 1e-3
    z_safe = torch.where(z.abs() < 1e-6, torch.full_like(z, 1e-6), z)
    return q_hom[..., :2] / z_safe[..., None], valid_z


def rot_z(deg: torch.Tensor) -> torch.Tensor:
    """(B,) in-plane angles in degrees -> (B, 3, 3) rotation matrices about the optical (z) axis."""
    a = torch.deg2rad(deg.to(torch.float32))
    cos, sin = torch.cos(a), torch.sin(a)
    o, one = torch.zeros_like(cos), torch.ones_like(cos)
    return torch.stack([
        torch.stack([cos, -sin, o], -1),
        torch.stack([sin, cos, o], -1),
        torch.stack([o, o, one], -1),
    ], -2)


def roll_deg_of_rotation(R: torch.Tensor, K: torch.Tensor, h_img: int, w_img: int, grid: int = 9) -> torch.Tensor:
    """In-plane roll (degrees, in (-180, 180]) of a camera rotation: the similarity-rotation angle about the
    principal point of the rotation homography K R K^-1 (least squares over a grid of pixels).

    For a pure rotation about the optical axis this is exactly that angle; for a rotation about an axis in the
    image plane it is ~0 (the image is skewed, not rolled), which is what a keypoint detector cares about.
    """
    H = H_from_RK(R.to(torch.float32), K.to(torch.float32))
    device, B = R.device, R.shape[0]
    u = torch.linspace(0.0, w_img - 1.0, grid, device=device)
    v = torch.linspace(0.0, h_img - 1.0, grid, device=device)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    pts = torch.stack([uu, vv], -1).flatten(0, 1)[None].expand(B, -1, -1)
    center = K.to(torch.float32)[:, :2, 2][:, None, :]                       # (B, 1, 2) principal point
    b = pts - center
    a = transform_pts(H, pts) - center
    cross = a[..., 1] * b[..., 0] - a[..., 0] * b[..., 1]                   # >0 for an anti-clockwise image rotation
    return torch.rad2deg(torch.atan2(cross.sum(1), (a * b).sum(dim=(1, 2))))


def normalized_pixel_map(h_img: int, w_img: int, device) -> torch.Tensor:
    """(1, 3, 3) affine map from pixel coordinates to the [-1, 1] sampling coordinates of ``align_corners=False``."""
    T = torch.tensor([[2.0 / w_img, 0.0, (1.0 - w_img) / w_img],
                      [0.0, 2.0 / h_img, (1.0 - h_img) / h_img],
                      [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)
    return T[None]


def resample_grid(h_img: int, w_img: int, pixel_map: torch.Tensor) -> torch.Tensor:
    """(B, h_img, w_img, 2) sampling grid so that ``grid_sample(img, grid)(p') = img(pixel_map^-1 p')``, i.e. the
    image is warped by the pixel-space homography ``pixel_map`` (source -> destination)."""
    B = pixel_map.shape[0]
    T = normalized_pixel_map(h_img, w_img, pixel_map.device)                # (1, 3, 3) pixel -> normalized
    # In normalized coordinates the same warp is T M T^-1; sampling needs its inverse (destination -> source).
    M_n = T @ pixel_map.to(torch.float32) @ torch.linalg.inv(T)
    dest_n = transform_pts(T.expand(B, -1, -1), pixel_grid(h_img, w_img, pixel_map.device).flatten(0, 1)[None])
    src_n = transform_pts(torch.linalg.inv(M_n), dest_n)
    return src_n.view(B, h_img, w_img, 2)


def warp_image(image: torch.Tensor, pixel_map: torch.Tensor) -> torch.Tensor:
    """Warp a (B, C, H, W) image by pixel-space homographies ``pixel_map`` (B, 3, 3), source -> destination:
    output(p') = image(pixel_map^-1 p'). Bilinear, zeros outside."""
    B, _, h, w = image.shape
    grid = resample_grid(h, w, pixel_map).to(image.dtype)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def translation_from_homography(H: torch.Tensor, R: torch.Tensor, K0: torch.Tensor, K1: torch.Tensor):
    """Seed of the translation direction from a (dominant-plane) homography: K1^-1 H K0 - R ~ u n^T is rank one.
    Returns the unit direction (B, 3) and the residual magnitude (B,) (about 0 for a pure rotation)."""
    M = torch.linalg.inv(K1.to(torch.float32)) @ H.to(torch.float32) @ torch.linalg.inv(K0.to(torch.float32)) - R.to(torch.float32)
    U, S, _ = torch.linalg.svd(M)
    return F.normalize(U[:, :, 0], dim=-1, eps=1e-6), S[:, 0]


def cheirality_sign(R: torch.Tensor, u: torch.Tensor, pts0: torch.Tensor, pts1: torch.Tensor, w: torch.Tensor,
                    K0: torch.Tensor, K1: torch.Tensor, return_fraction: bool = False):
    """(B,) +1 / -1: which of (R, +u) and (R, -u) puts more (weighted) correspondences in front of both cameras.
    The Sampson error alone cannot tell the sign of the translation.  With ``return_fraction`` also the weighted
    fraction of matches in front for that sign (a cheirality score used to rank pose hypotheses)."""
    p0 = torch.cat([pts0, torch.ones_like(pts0[..., :1])], -1).to(torch.float32)
    p1 = torch.cat([pts1, torch.ones_like(pts1[..., :1])], -1).to(torch.float32)
    x0 = torch.einsum("bij,bnj->bni", torch.linalg.inv(K0.to(torch.float32)), p0)
    x1 = torch.einsum("bij,bnj->bni", torch.linalg.inv(K1.to(torch.float32)), p1)
    Rx0 = torch.einsum("bij,bnj->bni", R.to(torch.float32), x0)              # (B, N, 3) = R x0
    # Z1 x1 - Z0 R x0 = u  ->  [x1, -Rx0] [Z1, Z0]^T = u : one 3x2 least-squares problem per point.
    A = torch.stack([x1, -Rx0], dim=-1)                                      # (B, N, 3, 2)
    AtA = torch.einsum("bnki,bnkj->bnij", A, A)                           # (B, N, 2, 2)
    Atb = torch.einsum("bnki,bk->bni", A, u.to(torch.float32))             # (B, N, 2)
    # Closed-form 2x2 solve with relative regularization: points without parallax (at the epipole) get depths ~0
    # and simply do not vote, instead of making the solver fail.
    a, b, c = AtA[..., 0, 0], AtA[..., 0, 1], AtA[..., 1, 1]
    eps = 1e-3 * (a + c).clamp_min(1e-12)
    aa, cc = a + eps, c + eps
    det = aa * cc - b * b
    ok = det.abs() > 1e-12
    det = torch.where(ok, det, torch.ones_like(det))
    z1 = (cc * Atb[..., 0] - b * Atb[..., 1]) / det
    z0 = (aa * Atb[..., 1] - b * Atb[..., 0]) / det
    lam = torch.stack([z1, z0], dim=-1) * ok[..., None].to(z1.dtype)       # (B, N, 2) = (Z1, Z0)
    weight = w.to(lam.dtype)
    front = ((lam[..., 1] > 0) & (lam[..., 0] > 0)).to(lam.dtype) * weight   # in front for +u ...
    behind = ((lam[..., 1] < 0) & (lam[..., 0] < 0)).to(lam.dtype) * weight  # ... and for -u (the solution flips sign)
    plus, minus = front.sum(1), behind.sum(1)
    sign = torch.where(plus >= minus, torch.ones_like(plus), -torch.ones_like(plus))
    if return_fraction:
        return sign, torch.maximum(plus, minus) / weight.sum(1).clamp_min(1e-6)
    return sign


def fundamental_eight_point(pts0: torch.Tensor, pts1: torch.Tensor, w: torch.Tensor, rounds: int = 2,
                            inlier_px: float = 8.0) -> torch.Tensor:
    """Weighted normalized eight-point algorithm (Hartley), followed by ``rounds`` re-weightings of the correspondences
    by the Sampson distance of the previous solution (Cauchy, radius ``inlier_px``).  Returns F (B, 3, 3), rank two.

    A linear least-squares problem has no seed and one global solution, but it is only as good as its inlier majority:
    the result is meant as a seed for the Sampson solver (:func:`estimate_relative_pose`), not as the answer.  That
    solver alone did not converge on wide baselines -- with exact correspondences on 40 held-out MegaDepth pairs its
    rotation error was 15.4 deg in median after four steps, 11.3 deg after sixteen (2026-12-06, probes/solver_probe.py):
    its seeds (the geometry token, the decomposition of a homography that is 58 deg off on a non-planar scene) lie
    outside the basin of convergence."""
    weight = torch.where(torch.isfinite(w), w.to(torch.float32), torch.zeros_like(w, dtype=torch.float32)).clamp_min(0.0)
    pts0 = torch.nan_to_num(pts0.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pts1 = torch.nan_to_num(pts1.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    B = pts0.shape[0]
    Fmat = torch.zeros(B, 3, 3, device=pts0.device)
    for round_index in range(rounds + 1):
        n0, T0 = _similarity_normalize(pts0, weight)            # n = T p
        n1, T1 = _similarity_normalize(pts1, weight)
        x, y = n0.unbind(-1)
        u, v = n1.unbind(-1)
        row = torch.stack([u * x, u * y, u, v * x, v * y, v, x, y, torch.ones_like(x)], dim=-1)   # n1 (x) n0, row major
        root = weight.sqrt()[..., None]
        _, _, Vh = torch.linalg.svd(torch.einsum("bni,bnj->bij", row * root, row * root))
        U, S, Vf = torch.linalg.svd(Vh[:, -1].view(B, 3, 3))
        two = torch.stack([S[:, 0], S[:, 1], torch.zeros_like(S[:, 0])], dim=-1)
        Fmat = T1.transpose(1, 2) @ (U @ torch.diag_embed(two) @ Vf) @ T0
        if round_index < rounds:
            Fmat = Fmat / Fmat.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-12)
            weight = weight / (1.0 + (sampson_distance(Fmat, pts0, pts1).abs() / inlier_px).square())
    return Fmat


def _decompose_essential_uv(U: torch.Tensor, Vh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pose candidates from the singular vectors of an essential matrix (any leading dimensions)."""
    W = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=U.device, dtype=torch.float32)
    R1, R2 = U.to(torch.float32) @ W @ Vh.to(torch.float32), U.to(torch.float32) @ W.transpose(0, 1) @ Vh.to(torch.float32)
    flip = lambda R: torch.where(torch.linalg.det(R)[..., None, None] < 0.0, -R, R)
    return flip(R1), flip(R2), U[..., :, 2].to(torch.float32)


def decompose_essential(E: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pose candidates of an essential matrix ``E = [u]_x R`` (``x_B = R x_A + t``): the two rotations of the
    decomposition, (B, 3, 3) each, and the translation direction ``u`` up to its sign, (B, 3)."""
    U, _, Vh = torch.linalg.svd(E.to(torch.float32))
    return _decompose_essential_uv(U, Vh)


def essential_seeds(pts0: torch.Tensor, pts1: torch.Tensor, w: torch.Tensor, K0: torch.Tensor, K1: torch.Tensor,
                    rounds: int = 2, inlier_px: float = 8.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``R1, R2, u``: the two pose candidates of :func:`fundamental_eight_point` in the camera frame (F = K1^-T E K0^-1,
    so E = K1^T F K0, projected onto the essential manifold).  They seed :func:`estimate_relative_pose`."""
    E = K1.to(torch.float32).transpose(1, 2) @ fundamental_eight_point(pts0, pts1, w, rounds, inlier_px) @ K0.to(torch.float32)
    E = E / E.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-12)
    U, S, Vh = torch.linalg.svd(E)
    sigma = 0.5 * (S[:, 0] + S[:, 1])
    E = U @ torch.diag_embed(torch.stack([sigma, sigma, torch.zeros_like(sigma)], dim=-1)) @ Vh
    return decompose_essential(E)


def sampled_pose_hypotheses(pts0: torch.Tensor, pts1: torch.Tensor, w: torch.Tensor, K0: torch.Tensor, K1: torch.Tensor,
                            samples: int = 384, score_points: int = 64, keep: int = 4, inlier_px: float = 8.0,
                            apart_deg: float = 10.0) -> tuple[torch.Tensor, torch.Tensor]:
    """``R, u``: ``keep`` pose hypotheses per pair, (B, keep, 3, 3) and (B, keep, 3), from ``samples`` minimal sets of
    eight correspondences -- the sampling of RANSAC, made deterministic (one fixed generator for every call and every
    pair) and confidence-aware (half of the sets come from the most confident quarter of the matches).  A set is solved
    in closed form (eight-point algorithm on camera rays, decomposition of the essential matrix); its four pose
    candidates are scored by the weighted number of matches within ``inlier_px`` (Sampson distance) among
    ``score_points`` of them; the best ``keep`` pairwise further apart in rotation than ``apart_deg`` are returned with
    the sign of ``u`` fixed by cheirality.  Eight inliers in a set: with 83 % correct matches 384 sets hold 87, with
    60 % still 6.4 in expectation.

    Seeds for :func:`estimate_relative_pose`: its Sampson solver converges only from inside its basin, and on a wide
    baseline neither the geometry token nor the homography decomposition is there (15.4 deg rotation error in median on
    40 held-out MegaDepth pairs with EXACT correspondences, 2026-12-06, probes/solver_probe.py).  The linear eight-point
    solution (:func:`essential_seeds`) is exact for an inlier majority but not robust: with 40 % gross outliers its
    candidates were 80-170 deg away."""
    device, B, N = pts0.device, pts0.shape[0], pts0.shape[1]
    w = torch.where(torch.isfinite(w), w.to(torch.float32), torch.zeros_like(w, dtype=torch.float32)).clamp_min(0.0)
    pts0 = torch.nan_to_num(pts0.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pts1 = torch.nan_to_num(pts1.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    p0 = torch.cat([pts0, torch.ones_like(pts0[..., :1])], -1)
    p1 = torch.cat([pts1, torch.ones_like(pts1[..., :1])], -1)
    K0, K1 = K0.to(torch.float32), K1.to(torch.float32)
    x0 = torch.einsum("bij,bnj->bni", torch.linalg.inv(K0), p0)                # camera rays
    x1 = torch.einsum("bij,bnj->bni", torch.linalg.inv(K1), p1)
    samples = max(8, int(samples))
    generator = torch.Generator(device="cpu").manual_seed(20261206)
    n_top = samples // 2
    draw = torch.cat([torch.randint(0, N, (samples - n_top, 8), generator=generator),
                      torch.randint(0, max(8, N // 4), (n_top, 8), generator=generator)], 0).to(device)   # (samples, 8)
    order = w.argsort(dim=1, descending=True)                                   # most confident first
    idx = order[:, draw]                                                         # (B, samples, 8)

    def gather(x):
        return x.gather(1, idx.reshape(B, -1)[..., None].expand(-1, -1, 3)).view(B, samples, 8, 3)

    row = (gather(x1)[..., :, None] * gather(x0)[..., None, :]).reshape(B * samples, 8, 9)      # x1 (x) x0, row major
    _, vectors = torch.linalg.eigh(row.transpose(1, 2) @ row)
    E = vectors[:, :, 0].view(B * samples, 3, 3)
    U, _, Vh = torch.linalg.svd(E)
    R1, R2, u = _decompose_essential_uv(U, Vh)      # the decomposition projects E onto the essential manifold itself
    R_c = torch.stack([R1, R1, R2, R2], 1).view(B, samples * 4, 3, 3)
    u_c = torch.stack([u, -u, u, -u], 1).view(B, samples * 4, 3)

    sub = torch.linspace(0, N - 1, min(int(score_points), N)).long().to(device)
    E_c = essential_from_Ru(R_c, u_c)
    line0 = torch.einsum("bcij,bnj->bcni", E_c, x0[:, sub])                    # E x0
    line1 = torch.einsum("bcji,bnj->bcni", E_c, x1[:, sub])                    # E^T x1
    num = (x1[:, None, sub] * line0).sum(-1)
    den = (line0[..., :2].square().sum(-1) + line1[..., :2].square().sum(-1) + 1e-12).sqrt()
    focal = 0.5 * (K0[:, 0, 0] + K0[:, 1, 1])
    dist = (num / den).abs() * focal[:, None, None]                             # Sampson distance in pixels
    score = ((dist < inlier_px).to(torch.float32) * w[:, None, sub]).sum(-1)    # (B, samples * 4)

    # the best candidates, pairwise apart in rotation (neighbouring sets give the same pose), at most ``keep``
    rows = torch.arange(B, device=device)[:, None]
    top = score.topk(min(16, score.shape[1]), dim=1).indices
    R_top = R_c[rows, top]
    mask = torch.zeros(B, top.shape[1], dtype=torch.bool, device=device)
    mask[:, 0] = True
    for j in range(1, top.shape[1]):
        far = torch.stack([rotation_error_deg(R_top[:, j], R_top[:, i]) for i in range(j)], 1)
        mask[:, j] = (((far > apart_deg) | ~mask[:, :j]).all(1)) & (mask.sum(1) < keep)
    chosen = torch.zeros(B, score.shape[1], dtype=torch.bool, device=device).scatter(1, top, mask)
    picked = score.masked_fill(~chosen, -1.0).topk(keep, dim=1).indices          # (B, keep), best first
    R_h, u_h = R_c[rows, picked], u_c[rows, picked]
    sign = cheirality_sign(R_h.flatten(0, 1), u_h.flatten(0, 1), pts0[:, None].expand(-1, keep, -1, -1).reshape(B * keep, N, 2),
                           pts1[:, None].expand(-1, keep, -1, -1).reshape(B * keep, N, 2), w[:, None].expand(-1, keep, -1).reshape(B * keep, N),
                           K0[:, None].expand(-1, keep, -1, -1).reshape(B * keep, 3, 3), K1[:, None].expand(-1, keep, -1, -1).reshape(B * keep, 3, 3))
    return R_h, u_h * sign.view(B, keep, 1)


def estimate_relative_pose(pts0: torch.Tensor, pts1: torch.Tensor, w: torch.Tensor, K0: torch.Tensor,
                           K1: torch.Tensor | None, R_seeds: torch.Tensor, u_seeds: torch.Tensor,
                           iters: int = 3, damping: float = 1e-2, inlier_px: float = 4.0,
                           screen: tuple[int, int] | None = None, linear_seeds: bool = True, samples: int = 384,
                           reference: tuple[torch.Tensor, torch.Tensor] | None = None,
                           polish_steps: int = 0, polish_px: float | None = None):
    """Multi-seed depth-free 5-DoF pose estimation: every (R, u) seed is refined by the Sampson LM solver; the
    seed with the best inlier ratio x cheirality (matches in front of both cameras) is kept -- a deterministic
    alternative to RANSAC.  On planar scenes two-view geometry is ambiguous (a family of poses has zero Sampson
    error); cheirality then picks the physically valid member, and the homography stays authoritative.

    With ``linear_seeds`` the two pose candidates of the normalized eight-point algorithm (:func:`essential_seeds`,
    re-weighted twice by the Sampson distance) and ``keep`` hypotheses from minimal sets of correspondences
    (:func:`sampled_pose_hypotheses`: the sampling of RANSAC, deterministic and confidence-aware) join the seeds as
    (R, u) pairs.  They are what makes wide baselines solvable: the LM converges only from inside its basin, and the
    token / homography seeds are tens of degrees away there.

    Args:
        pts0, pts1: (B, N, 2); w: (B, N); R_seeds: (B, S, 3, 3); u_seeds: (B, S, 3).
        screen: hypothesis screening ``(after, keep)``: every seed takes ``after`` steps, then only the ``keep`` best
            ones (inlier ratio x cheirality) are refined for the remaining steps.  ``None`` refines every seed.
        reference: ``(R, support)`` of a homography, (B, 3, 3) and (B,).  A dominant plane leaves two poses with the
            same epipolar error (the twisted pair) and the cheirality cannot tell them apart; the homography is then
            authoritative, so its rotation breaks the tie in proportion to the homography's own support (on a wide
            baseline the support is about 0.25 and a wrong reference costs at most 12 % of the score).
        polish_steps / polish_px: further Levenberg-Marquardt steps on the winner alone, with this Cauchy radius
            (``None`` = the search radius).  Off by default: on noisy inliers eight steps moved the rotation error from
            1.7 to 1.6 deg in median, and with 40 % gross outliers they pulled one pair's direction 12-32 deg away,
            the more the wider the radius (2026-12-06, probes/chain_probe.py).
    Returns:
        R (B, 3, 3), u (B, 3) with the cheirality sign fixed, E, F, stats of the winner and its seed index (B,).
    """
    K1 = K0 if K1 is None else K1
    if linear_seeds:
        # appended as paired seeds: the two linear candidates (R1, u), (R2, u) and ``keep`` sampled hypotheses; the sign
        # of u is fixed by the cheirality below
        R_l1, R_l2, u_l = essential_seeds(pts0, pts1, w, K0, K1, inlier_px=inlier_px)
        R_h, u_h = sampled_pose_hypotheses(pts0, pts1, w, K0, K1, samples=samples, inlier_px=inlier_px)
        R_seeds = torch.cat([R_seeds, R_l1[:, None], R_l2[:, None], R_h], dim=1)
        u_seeds = torch.cat([u_seeds, u_l[:, None], u_l[:, None], u_h], dim=1)
    B, S = R_seeds.shape[0], R_seeds.shape[1]
    rep = lambda t: t.repeat_interleave(S, dim=0)
    pts0s, pts1s, ws, K0s, K1s = rep(pts0), rep(pts1), rep(w), rep(K0), rep(K1)
    if screen is None or screen[0] >= iters or screen[1] >= S:
        R_all, u_all, E_all, F_all, stats = refine_essential_sampson(
            pts0s, pts1s, ws, K0s, K1s, R_seeds.flatten(0, 1), u_seeds.flatten(0, 1), iters=iters, damping=damping, inlier_px=inlier_px)
        sign, front = cheirality_sign(R_all, u_all, pts0s, pts1s, ws, K0s, K1s, return_fraction=True)
        seed_of, count = torch.arange(S, device=pts0.device)[None].expand(B, -1), S
    else:
        R1, u1, _, _, stats1 = refine_essential_sampson(
            pts0s, pts1s, ws, K0s, K1s, R_seeds.flatten(0, 1), u_seeds.flatten(0, 1), iters=screen[0], damping=damping, inlier_px=inlier_px)
        sign1, front1 = cheirality_sign(R1, u1, pts0s, pts1s, ws, K0s, K1s, return_fraction=True)
        seed_of = (stats1["inlier_ratio"] * front1).view(B, S).topk(screen[1], dim=1).indices      # (B, keep)
        pick = (torch.arange(B, device=pts0.device)[:, None] * S + seed_of).flatten()
        R_all, u_all, E_all, F_all, stats = refine_essential_sampson(
            pts0s[pick], pts1s[pick], ws[pick], K0s[pick], K1s[pick], R1[pick], u1[pick],
            iters=iters - screen[0], damping=damping, inlier_px=inlier_px)
        sign, front = cheirality_sign(R_all, u_all, pts0s[pick], pts1s[pick], ws[pick], K0s[pick], K1s[pick], return_fraction=True)
        count = screen[1]
    sign, front = sign.view(B, count), front.view(B, count)
    score = stats["inlier_ratio"].view(B, count) * front
    if reference is not None:
        R_ref, support = reference[0].to(R_all), reference[1].to(front).clamp(0.0, 1.0)
        apart = rotation_error_deg(R_ref[:, None].expand(-1, count, -1, -1).reshape(-1, 3, 3), R_all).view(B, count)
        score = score * (1.0 - 0.5 * support[:, None] * apart / 180.0)
    best = score.argmax(dim=1)
    rows = torch.arange(B, device=pts0.device)
    R = R_all.view(B, count, 3, 3)[rows, best]
    u = F.normalize(u_all.view(B, count, 3)[rows, best] * sign[rows, best][:, None], dim=-1, eps=1e-6)
    E = essential_from_Ru(R, u)
    Fmat = fundamental_from_E(E, K0, K1)
    stats["front_fraction"] = front.flatten()
    winner = {k: v.view(B, count, *v.shape[1:])[rows, best] for k, v in stats.items()}
    if polish_steps > 0:
        # The winner alone, with more steps (off by default, see the docstring).  The reported inlier ratio keeps the
        # search radius (the gate's scale).
        R, u, _, _, polished = refine_essential_sampson(pts0, pts1, w, K0, K1, R, u, iters=polish_steps,
                                                          inlier_px=inlier_px if polish_px is None else polish_px)
        sign = cheirality_sign(R, u, pts0, pts1, w, K0, K1)
        u = F.normalize(u * sign[:, None], dim=-1, eps=1e-6)
        E = essential_from_Ru(R, u)
        Fmat = fundamental_from_E(E, K0, K1)
        clean = torch.where(torch.isfinite(w), w.to(torch.float32), torch.zeros_like(w, dtype=torch.float32)).clamp_min(0.0)
        winner.update({k: v for k, v in polished.items() if k != "inlier_ratio"})
        winner["inlier_ratio"] = ((sampson_distance(Fmat, pts0, pts1).abs() < inlier_px).to(clean.dtype) * clean).sum(1) / clean.sum(1).clamp_min(1e-6)
    return R, u, E, Fmat, winner, seed_of[rows, best]

