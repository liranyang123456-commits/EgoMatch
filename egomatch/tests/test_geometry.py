"""Numerical checks for egomatch.geometry (run: python -m pytest egomatch/tests -q  or  python egomatch/tests/test_geometry.py)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from egomatch import geometry as G  # noqa: E402


def _rot(axis, deg):
    return cv2.Rodrigues(np.array(axis) / np.linalg.norm(axis) * np.deg2rad(deg))[0]


def test_flow_matches_numpy_reprojection():
    torch.manual_seed(0)
    K = torch.tensor([[[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]]])
    R = torch.from_numpy(_rot([0.3, -0.8, 0.5], 24.0)).float()[None]
    t = torch.tensor([[0.21, -0.12, 0.33]])
    depth = torch.rand(1, 120, 160) * 3 + 0.5
    flow, pts_b, uv_b = G.flow_from_pose_depth(depth, R, t, K)
    # numpy reference
    u, v = np.meshgrid(np.arange(160.0), np.arange(120.0))
    X = np.stack([(u - 318.6) / 517.3 * depth[0].numpy(), (v - 255.3) / 516.5 * depth[0].numpy(), depth[0].numpy()], -1)
    Xb = X @ R[0].numpy().T + t[0].numpy()
    ub = 517.3 * Xb[..., 0] / Xb[..., 2] + 318.6
    vb = 516.5 * Xb[..., 1] / Xb[..., 2] + 255.3
    ref = np.stack([ub - u, vb - v], 0)
    assert np.abs(flow[0].numpy() - ref).max() < 1e-2, np.abs(flow[0].numpy() - ref).max()
    assert torch.allclose(pts_b, torch.from_numpy(Xb).float(), atol=1e-4)
    assert flow.shape == (1, 2, 120, 160)


def test_pure_rotation_flow_equals_homography_flow():
    """With no translation, pose-depth flow must equal the K R K^-1 homography flow for every pixel."""
    K = torch.tensor([[[500.0, 0, 160.0], [0, 480.0, 120.0], [0, 0, 1]]])
    R = torch.from_numpy(_rot([0.2, 0.9, -0.4], 35.0)).float()[None]
    t = torch.zeros(1, 3)
    depth = torch.rand(1, 240, 320) * 5 + 0.5
    flow, _, _ = G.flow_from_pose_depth(depth, R, t, K)
    H = G.H_from_RK(R, K)
    pix = G.pixel_grid(240, 320).flatten(0, 1)[None]
    flow_H = (G.transform_pts(H, pix) - pix).view(1, 240, 320, 2).permute(0, 3, 1, 2)
    assert torch.allclose(flow, flow_H, atol=1e-3), (flow - flow_H).abs().max()


def test_covisibility_detects_occlusion_and_out_of_frame():
    K = torch.tensor([[[500.0, 0, 160.0], [0, 480.0, 120.0], [0, 0, 1]]])
    R = torch.eye(3)[None]
    # Two planes: left half near (0.5 m), right half far (3 m). Camera translates along +x by 0.3 m.
    t = torch.tensor([[0.3, 0.0, 0.0]])
    depth_a = torch.full((1, 240, 320), 0.5)
    depth_a[..., 160:] = 3.0
    # Geometry: far pixels (x >= 160, z = 3 m) shift by 500 * 0.3 / 3 = +50 px -> stay inside the frame
    # while x <= 267. Near pixels (x < 160, z = 0.5 m) shift by +300 px -> leave the frame unless x < ~17.
    flow, pts_b, uv_b = G.flow_from_pose_depth(depth_a, R, t, K)
    assert torch.allclose(flow[0, 0, :, 200], torch.full((240,), 50.0), atol=0.5)
    assert torch.allclose(flow[0, 0, :, 100], torch.full((240,), 300.0), atol=0.5)

    # Scenario A: in B the near plane covers the whole image (depth 0.5 everywhere).
    cov = G.covisibility(pts_b, uv_b, torch.full((1, 240, 320), 0.5))
    assert cov[0, :, 5:15].bool().all()         # near plane, still inside the frame, depth agrees
    assert not cov[0, :, 20:160].bool().any()   # near plane, out of frame
    assert not cov[0, :, 160:].bool().any()     # far plane, occluded by the near plane

    # Scenario B: in B only the far plane is there (depth 3 everywhere).
    cov_far = G.covisibility(pts_b, uv_b, torch.full((1, 240, 320), 3.0))
    assert cov_far[0, :, 160:265].bool().all()  # far plane, inside the frame, depth agrees
    assert not cov_far[0, :, 270:].bool().any() # far plane, out of frame
    assert not cov_far[0, :, 20:160].bool().any()  # near plane, not present in B


def test_fit_homography_matches_opencv():
    """Noisy synthetic correspondences: our weighted fit must agree with OpenCV's least-squares homography."""
    rng = np.random.default_rng(0)
    H_true = np.array([[0.92, -0.25, 31.0], [0.21, 1.05, -17.0], [0.00012, -0.00008, 1.0]])
    pts0 = rng.uniform([20, 20], [620, 460], size=(400, 2))
    hom = np.c_[pts0, np.ones(400)] @ H_true.T
    pts1 = hom[:, :2] / hom[:, 2:3] + rng.normal(0, 1.0, (400, 2))
    H_cv, _ = cv2.findHomography(pts0.astype(np.float32), pts1.astype(np.float32), 0)
    H_cv = H_cv / H_cv[2, 2]
    t0, t1 = torch.from_numpy(pts0).float()[None], torch.from_numpy(pts1).float()[None]
    H_me = G.fit_homography(t0, t1)
    H_me_n = (H_me[0] / H_me[0, 2, 2]).numpy()
    # OpenCV minimizes the forward transfer error, we minimize the symmetric one: the matrices may differ
    # slightly under noise, but the induced warps must agree to well below the noise level ...
    corners = torch.tensor([[[0.0, 0.0], [640.0, 0.0], [640.0, 480.0], [0.0, 480.0], [320.0, 240.0]]])
    diff = (G.transform_pts(H_me, corners) - G.transform_pts(torch.from_numpy(H_cv).float()[None], corners))[0]
    assert diff.norm(dim=-1).max() < 0.5, diff
    # ... and both must sit on top of the true warp in the image domain.
    diff_true = (G.transform_pts(H_me, corners)[0].numpy() - cv2.perspectiveTransform(corners[0].numpy().reshape(-1, 1, 2), H_true).reshape(-1, 2))
    assert np.linalg.norm(diff_true, axis=1).max() < 0.5, diff_true
    # Our solution must be a (local) minimum of our own objective: symmetric transfer error.
    def sym_err(H):
        H = H / H[2, 2]
        f = np.linalg.norm(cv2.perspectiveTransform(pts0.reshape(-1, 1, 2), H).reshape(-1, 2) - pts1, axis=1)
        b = np.linalg.norm(cv2.perspectiveTransform(pts1.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2) - pts0, axis=1)
        return (f ** 2).mean() + (b ** 2).mean()
    assert sym_err(H_me_n) <= sym_err(H_cv) + 1e-6, (sym_err(H_me_n), sym_err(H_cv))


def test_fit_homography_is_robust_to_wrong_matches_via_weights():
    rng = np.random.default_rng(1)
    H_true = G.H_from_similarity(torch.tensor([1.1]), torch.tensor([28.0]), torch.tensor([12.0]), torch.tensor([-30.0]))[0].numpy()
    pts0 = rng.uniform([20, 20], [620, 460], size=(300, 2))
    hom = np.c_[pts0, np.ones(300)] @ H_true.T
    pts1 = hom[:, :2] / hom[:, 2:3]
    # Corrupt 60% of the correspondences: without weights the fit is unusable, with weights it is exact.
    bad = rng.random(300) < 0.6
    pts1_noisy = pts1 + bad[:, None] * rng.uniform(-150, 150, (300, 2)) + rng.normal(0, 0.5, (300, 2))
    w = torch.from_numpy((~bad).astype(np.float32))[None]
    H_plain = G.fit_homography(torch.from_numpy(pts0).float()[None], torch.from_numpy(pts1_noisy).float()[None])[0]
    H_w = G.fit_homography(torch.from_numpy(pts0).float()[None], torch.from_numpy(pts1_noisy).float()[None], w)
    q = G.transform_pts(H_w, torch.from_numpy(pts0).float()[None])[0].numpy()
    assert np.abs(q - pts1).max() < 1.5, np.abs(q - pts1).max()
    conf = G.homography_confidence(H_w, torch.from_numpy(pts0).float()[None], torch.from_numpy(pts1_noisy).float()[None], w).item()
    assert conf > 0.95


def test_fit_homography_gradients_are_finite_and_useful():
    torch.manual_seed(0)
    H_true = G.H_from_similarity(torch.tensor([1.0, 1.2]), torch.tensor([20.0, -35.0]), torch.tensor([10.0]), torch.tensor([-5.0]))
    pts0 = torch.rand(2, 200, 2) * torch.tensor([600.0, 440.0]) + 20
    target = G.transform_pts(H_true, pts0)
    pred = (target + 6.0).clone().requires_grad_(True)      # a constant 6 px offset as "flow prediction"
    H = G.fit_homography(pts0, pred)
    loss = (G.transform_pts(H, pts0) - target).square().sum()
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    # Gradient of the fitted-warp loss wrt the predicted points must be non-zero (the layer is trainable).
    assert pred.grad.abs().mean() > 1e-3


def test_uncertainty_is_larger_with_fewer_or_noisier_matches():
    torch.manual_seed(0)
    H_true = G.H_from_similarity(torch.tensor([1.0, 1.0]), torch.tensor([15.0]), torch.tensor([8.0]), torch.tensor([-4.0]))
    pts0 = torch.rand(2, 300, 2) * torch.tensor([600.0, 440.0]) + 20
    pts1 = G.transform_pts(H_true, pts0)
    pts1[1] += torch.randn_like(pts1[1]) * 6.0
    H, stats = G.fit_homography(pts0, pts1, return_stats=True)
    var = G.homography_uncertainty(stats, 480, 640)
    assert var.shape == (2, 480, 640) and torch.isfinite(var).all()
    assert var[1].mean() > 20 * var[0].mean(), (var[0].mean(), var[1].mean())
    assert var[0].mean() < 1.0, var[0].mean()


def test_fit_gradient_magnitude_is_tame():
    """A pixel-unit flow loss on the fitted warp (e.g. summing over all image pixels) must not produce
    huge gradients on the putative correspondences. Raw-pixel Gauss-Newton gave ~1e7 here."""
    torch.manual_seed(0)
    H_true = G.H_from_similarity(torch.tensor([1.0]), torch.tensor([25.0]), torch.tensor([14.0]), torch.tensor([-6.0]))
    pts0 = torch.rand(1, 768, 2) * torch.tensor([640.0, 480.0])
    pred = (G.transform_pts(H_true, pts0) + torch.randn_like(pts0) * 2.0).requires_grad_(True)
    H = G.fit_homography(pts0, pred)
    grid = torch.rand(1, 8192, 2) * torch.tensor([640.0, 480.0])
    loss = G.transform_pts(H, grid).square().mean()
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert pred.grad.abs().max() < 1e3, pred.grad.abs().max().item()


def test_homography_well_behaved_guard():
    good = G.H_from_similarity(torch.tensor([1.0, 1.0]), torch.tensor([30.0]), torch.tensor([10.0]), torch.tensor([-5.0]))
    assert G.homography_is_well_behaved(good, 480, 640).all()
    # Strong perspective term: the horizon line 0.004 x + 0.003 y - 1 = 0 crosses the image.
    bad = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.004, 0.003, -1.0]]])
    assert not G.homography_is_well_behaved(bad, 480, 640).any()


def test_grid_to_sample_aligns_images():
    """Warping B with the true H must reproduce A. Use a smooth image: bilinear sampling of white noise
    blurs regardless of the geometry, so noise would not test the warp itself."""
    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    img_a = np.stack([0.5 + 0.4 * np.sin(xx / 13.0) * np.cos(yy / 17.0),
                      0.5 + 0.4 * np.cos(xx / 21.0 + 0.3),
                      0.5 + 0.4 * np.sin(yy / 9.0 + xx / 31.0)], axis=-1).astype(np.float32)
    # Rotate about the image center, otherwise a 20 degree rotation about the corner pushes most content away.
    about_center = torch.tensor([[1.0, 0, 160.0], [0, 1, 120.0], [0, 0, 1.0]])
    back = torch.tensor([[1.0, 0, -160.0], [0, 1, -120.0], [0, 0, 1.0]])
    H = about_center @ G.H_from_similarity(torch.tensor([1.0]), torch.tensor([-20.0]),
                                           torch.tensor([0.0]), torch.tensor([0.0])) @ back
    # img_b(p_b) = img_a(H^-1 p_b)
    grid = G.grid_to_sample(torch.linalg.inv(H), 240, 320)
    img_b = torch.nn.functional.grid_sample(torch.from_numpy(img_a).permute(2, 0, 1)[None], grid, align_corners=False)
    grid_back = G.grid_to_sample(H, 240, 320)
    img_a2 = torch.nn.functional.grid_sample(img_b, grid_back, align_corners=False)[0].permute(1, 2, 0).numpy()
    inner = img_a2[30:-30, 30:-30]
    err = np.abs(inner - img_a[30:-30, 30:-30]).mean()
    assert err < 0.01, err


def test_downsampled_map_uses_fullres_normalized_coordinates():
    """Sampling an 8x average-pooled map at a full-resolution pixel coordinate q with the grid
    (2 q + 1) / W - 1 must be exact: with q at the cell centers the map comes back unchanged. EgoDec relies on
    this to canonicalize 1/8 features with a full-resolution flow."""
    H, W = 64, 96
    feat = torch.rand(1, 5, H // 8, W // 8)
    cells = G.cell_centers(H // 8, W // 8, 8)                                  # (h8, w8, 2) in full-res pixels
    gx = (2.0 * cells[..., 0] + 1.0) / W - 1.0
    gy = (2.0 * cells[..., 1] + 1.0) / H - 1.0
    grid = torch.stack([gx, gy], dim=-1)[None]
    out = torch.nn.functional.grid_sample(feat, grid, mode="bilinear", align_corners=False)
    assert torch.allclose(out, feat, atol=1e-5), (out - feat).abs().max()
    # And a half-cell shift must land exactly halfway between two neighboring cells.
    shifted = grid.clone()
    shifted[..., 0] += 1.0 / (W // 8)
    out_s = torch.nn.functional.grid_sample(feat, shifted, mode="bilinear", align_corners=False)
    assert torch.allclose(out_s[..., :-1], 0.5 * (feat[..., :-1] + feat[..., 1:]), atol=1e-5)


def test_decompose_rotation():
    K = torch.tensor([[[500.0, 0, 160.0], [0, 480.0, 120.0], [0, 0, 1.0]]])
    R = torch.from_numpy(_rot([0.3, 0.8, -0.5], 40.0)).float()[None]
    assert G.rotation_error_deg(R, G.decompose_rotation(G.H_from_RK(R, K), K)).item() < 1e-3


def test_fit_homography_batch_is_independent():
    """Regression: the Hartley normalization once broadcast (B, 1) * (B,) to (B, B), so every sample of a batch
    used sample 0's centroid and came back with a wrong translation (21 px on exact data)."""
    rng = np.random.default_rng(3)
    B, N = 4, 200
    pts0 = rng.uniform([20, 20], [620, 460], size=(B, N, 2))
    pts1 = np.empty_like(pts0)
    for b in range(B):
        Hb = np.array([[1.0 + 0.1 * b, -0.05 * b, 25.0 * b], [0.04 * b, 1.0, -11.0 * b], [0.0001 * b, -0.00005 * b, 1.0]])
        hom = np.c_[pts0[b], np.ones(N)] @ Hb.T
        pts1[b] = hom[:, :2] / hom[:, 2:3]
    t0, t1 = torch.from_numpy(pts0).float(), torch.from_numpy(pts1).float()
    H = G.fit_homography(t0, t1, iters=3)
    err = (G.transform_pts(H, t0) - t1).norm(dim=-1).amax(dim=1)
    assert (err < 1e-2).all(), err
    single = torch.cat([G.fit_homography(t0[b:b + 1], t1[b:b + 1], iters=3) for b in range(B)])
    assert torch.allclose(H / H[:, 2:3, 2:3], single / single[:, 2:3, 2:3], atol=1e-4)


def test_sampson_jacobian_matches_autograd():
    """The closed-form Jacobian of the Sampson LM must equal vmap(jacrev), which the solver used before it was
    replaced for speed (the autograd version stays here as the reference)."""
    rng = np.random.default_rng(5)
    B, N = 3, 64
    K = torch.tensor([[[520.0, 0, 319.0], [0, 520.0, 239.0], [0, 0, 1.0]]]).expand(B, -1, -1)
    R = torch.stack([torch.from_numpy(_rot([0.3, -0.7, 0.2], 12.0 + 10.0 * b)).float() for b in range(B)])
    u = torch.nn.functional.normalize(torch.from_numpy(rng.normal(size=(B, 3))).float(), dim=-1)
    b1, b2 = G.tangent_basis_s2(u)
    pts0 = torch.from_numpy(rng.uniform([10, 10], [630, 470], size=(B, N, 2))).float()
    pts1 = pts0 + torch.from_numpy(rng.normal(scale=15.0, size=(B, N, 2))).float()
    inv = torch.linalg.inv(K)
    x0 = torch.einsum("bij,bnj->bni", inv, torch.cat([pts0, torch.ones_like(pts0[..., :1])], -1))
    x1 = torch.einsum("bij,bnj->bni", inv, torch.cat([pts1, torch.ones_like(pts1[..., :1])], -1))
    jac_ref, res_ref = G._JAC_SAMPSON(torch.zeros(B, 5), x0, x1, R, u, b1, b2)
    jac, res = G._sampson_jacobian(x0, x1, R, u, b1, b2)
    assert (res - res_ref).abs().max() < 1e-5
    assert (jac - jac_ref).abs().max() < 1e-4 * jac_ref.abs().max(), ((jac - jac_ref).abs().max(), jac_ref.abs().max())


def test_symmetric_jacobian_matches_autograd():
    """The closed-form Jacobian of the homography LM (forward + backward transfer, chained through H^-1) must equal
    vmap(jacrev)."""
    rng = np.random.default_rng(7)
    B, N = 3, 40
    pts0 = torch.from_numpy(rng.uniform([-1.5, -1.5], [1.5, 1.5], size=(B, N, 2))).float()
    Hb = np.array([[1.05, -0.08, 0.2], [0.06, 0.97, -0.15], [0.01, -0.02, 1.0]])
    hom = np.concatenate([pts0.numpy(), np.ones((B, N, 1))], -1) @ Hb.T
    pts1 = torch.from_numpy(hom[..., :2] / hom[..., 2:3]).float()
    h = torch.from_numpy(Hb).float().flatten()[None].expand(B, -1).contiguous() + 0.01 * torch.randn(B, 9)
    jac_ref, res_ref = G._JAC_RESIDUAL(h, pts0, pts1)
    jac, res = G._symmetric_jacobian(h, pts0, pts1)
    assert (res - res_ref).abs().max() < 1e-5, (res - res_ref).abs().max()
    assert (jac - jac_ref).abs().max() < 1e-4 * jac_ref.abs().max(), ((jac - jac_ref).abs().max(), jac_ref.abs().max())


def test_eight_point_seeds_recover_a_wide_baseline_pose():
    """A 40-degree rotation about a random axis, 40 % outliers: the decomposition of an exact essential matrix returns
    its pose, the eight-point fundamental matrix is exact on clean correspondences, and the Sampson solver reaches the
    pose in four steps once the eight-point candidates are among its seeds (alone it starts from the identity and the
    in-plane folds, tens of degrees away: see probes/solver_probe.py)."""
    torch.manual_seed(3)
    B, N = 4, 400
    K = torch.tensor([[500.0, 0.0, 320.0], [0.0, 500.0, 256.0], [0.0, 0.0, 1.0]])[None].expand(B, -1, -1).contiguous()
    R = G.so3_exp(torch.nn.functional.normalize(torch.randn(B, 3), dim=-1) * 0.7)
    u = torch.nn.functional.normalize(torch.randn(B, 3), dim=-1)
    R1, R2, u_decomposed = G.decompose_essential(G.essential_from_Ru(R, u))
    err = lambda R_est: G.rotation_error_deg(R, R_est)
    assert torch.minimum(err(R1), err(R2)).max() < 0.1, torch.minimum(err(R1), err(R2))       # float32 SVD: 0.03 deg
    assert torch.nn.functional.cosine_similarity(u_decomposed, u, dim=-1).abs().min() > 1.0 - 1e-5

    pts0 = torch.rand(B, N, 2) * torch.tensor([640.0, 512.0])
    rays = torch.cat([pts0, torch.ones(B, N, 1)], -1) @ torch.linalg.inv(K[0]).T
    X = rays * (2.0 + 3.0 * torch.rand(B, N, 1))
    Xb = torch.einsum("bij,bnj->bni", R, X) + 0.5 * u[:, None]
    pts1 = torch.einsum("bij,bnj->bni", K, Xb / Xb[..., 2:3])[..., :2]
    inside = (Xb[..., 2] > 0.2) & (pts1 > 0.0).all(-1) & (pts1 < torch.tensor([640.0, 512.0])).all(-1)
    clean = G.sampson_distance(G.fundamental_eight_point(pts0, pts1, inside.float(), rounds=0), pts0, pts1).abs()
    assert (clean[inside] < 0.05).all(), clean[inside].max()
    outliers = torch.rand(B, N) < 0.4                                             # wrong correspondences with full weight
    pts1 = torch.where(outliers[..., None], torch.rand(B, N, 2) * torch.tensor([640.0, 512.0]), pts1)

    eye = torch.eye(3)[None].expand(B, -1, -1)
    folds = [eye] + [G.rot_z(torch.full((B,), a)) for a in (90.0, -90.0, 180.0)]
    R_seeds, u_seeds = torch.stack(folds, 1), torch.stack([eye[:, i] for i in range(3)] + [-eye[:, i] for i in range(3)], 1)
    n_r, n_u = R_seeds.shape[1], u_seeds.shape[1]
    seeds = (R_seeds[:, :, None].expand(B, n_r, n_u, 3, 3).reshape(B, n_r * n_u, 3, 3),
             u_seeds[:, None, :].expand(B, n_r, n_u, 3).reshape(B, n_r * n_u, 3))
    alone = G.estimate_relative_pose(pts0, pts1, inside.float(), K, K, *seeds, iters=4, inlier_px=8.0, linear_seeds=False)
    seeded = G.estimate_relative_pose(pts0, pts1, inside.float(), K, K, *seeds, iters=4, inlier_px=8.0)
    print(f"   rotation error, identity / fold seeds: alone {err(alone[0]).tolist()} deg, with the eight-point seeds {err(seeded[0]).tolist()} deg")
    assert err(seeded[0]).max() < 3.0, err(seeded[0])                # 40 % gross outliers: 1-2.6 deg, against 11-27 deg alone
    direction = torch.nn.functional.cosine_similarity(seeded[1], u, dim=-1)
    print(f"   direction: cosine with the truth {direction.tolist()}")              # 40 % gross outliers, four steps
    assert direction.min() > 0.98, direction                                          # cheirality fixed the sign: no negative cosine


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
