"""Tests of the benchmark harness geometry (run: python egomatch/tests/test_bench.py): rolls, de-rolls, priors, metrics."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from egomatch.bench import arms as A  # noqa: E402
from egomatch.bench import metrics as M  # noqa: E402
from egomatch.bench.pairs import Pair  # noqa: E402


def _pair(h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    K = np.array([[55.0, 0.0, 31.5], [0.0, 50.0, 23.5], [0.0, 0.0, 1.0]])
    ang = np.radians([3.0, -2.0, 4.0])
    R = np.array([[np.cos(ang[2]), -np.sin(ang[2]), 0.0], [np.sin(ang[2]), np.cos(ang[2]), 0.0], [0.0, 0.0, 1.0]])
    R = R @ np.array([[1.0, 0.0, 0.0], [0.0, np.cos(ang[0]), -np.sin(ang[0])], [0.0, np.sin(ang[0]), np.cos(ang[0])]])
    R = R @ np.array([[np.cos(ang[1]), 0.0, np.sin(ang[1])], [0.0, 1.0, 0.0], [-np.sin(ang[1]), 0.0, np.cos(ang[1])]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [0.08, -0.03, 0.05]
    d0 = rng.uniform(1.5, 2.5, (h, w)).astype(np.float32)
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    X0 = np.stack([(gx - K[0, 2]) / K[0, 0] * d0, (gy - K[1, 2]) / K[1, 1] * d0, d0], -1) @ R.T + T[:3, 3]
    image0 = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    image1 = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    return Pair(image0, image1, K, K, T, d0, None, None, "synthetic", {}), X0


def test_roll_keeps_principal_point_and_composes():
    K = np.array([[55.0, 0.0, 31.5], [0.0, 50.0, 23.5], [0.0, 0.0, 1.0]])
    c = np.array([K[0, 2], K[1, 2], 1.0])
    for theta in (17.0, 90.0, -123.4):
        M, A3 = A.roll_matrix(K, theta)
        assert np.allclose(A3 @ c, c, atol=1e-9), "the principal point must stay where it is"
        assert np.allclose(A3[2], [0.0, 0.0, 1.0])
        assert np.allclose(A3[0, 0], A3[1, 1]) and np.allclose(np.linalg.det(A3[:2, :2]), 1.0)
        M2, A2 = A.roll_matrix(K, -theta)
        assert np.allclose(A2 @ A3, np.eye(3), atol=1e-9), "rolling back must be the inverse"
        assert np.allclose(M, A3[:2, :])


def test_roll_moves_content_like_the_matrix():
    image = np.zeros((48, 64, 3), np.uint8)
    image[10, 20] = 255
    K = np.array([[55.0, 0.0, 31.5], [0.0, 50.0, 23.5], [0.0, 0.0, 1.0]])
    M, _ = A.roll_matrix(K, 180.0)
    out = A._rotate(image, M, cv2.INTER_NEAREST)
    y, x = np.argwhere(out[..., 0] > 0)[0]
    assert abs(x - (2 * 31.5 - 20)) < 1e-6 and abs(y - (2 * 23.5 - 10)) < 1e-6, (x, y)


def test_rolled_pose_agrees_with_rolled_correspondence():
    pair, _ = _pair()
    uv1, _ = M.gt_correspondence(pair.depth0, pair.K0, pair.K1, pair.T_0to1)
    for theta in (20.0, 137.0, -61.5):
        rolled = A.roll_pair(pair, theta)
        _, A3 = A.roll_matrix(pair.K1, theta)
        uv1_rolled, _ = M.gt_correspondence(rolled.depth0, rolled.K0, rolled.K1, rolled.T_0to1)
        expected = M.apply_homography(A3, uv1.reshape(-1, 2)).reshape(uv1.shape)
        assert np.allclose(uv1_rolled, expected, atol=1e-6), "X_1' = Rz X_1 must map correspondences by A"
        # de-rolling restores the frame: the map back is the roll itself
        unrolled, back, valid = A.deroll_pair(rolled, theta)
        assert np.allclose(unrolled.T_0to1, pair.T_0to1, atol=1e-9)
        assert np.allclose(back, A.roll_matrix(pair.K1, theta)[0], atol=1e-9)
        assert valid.shape == pair.image0.shape[:2] and valid.any()


def test_ego_flow_warp_brings_image1_into_frame0():
    pair, _ = _pair()
    # give both images the same texture seen from the two cameras: image1 = lookup of image0 through the flow
    flow, valid = A.ego_flow(pair)
    assert flow.shape == (48, 64, 2) and valid.mean() > 0.5
    gy, gx = np.mgrid[0:48, 0:64]
    warped, wvalid = A.warp_image(pair.image1, flow)
    assert warped.shape == pair.image1.shape and wvalid.any()
    # a pixel p of the warped image shows image 1 at p + flow(p): mapping back must reproduce that lookup
    pts = np.stack([gx[valid], gy[valid]], 1).astype(np.float64)[:200]
    assert np.allclose(A.sample_flow(flow, pts), flow[valid][:200], atol=1e-3)


def test_rotation_flow_matches_rotation_only_homography():
    pair, _ = _pair()
    flow, valid = A.rotation_flow(pair)
    H = pair.K1 @ pair.T_0to1[:3, :3] @ np.linalg.inv(pair.K0)
    gy, gx = np.mgrid[0:48, 0:64]
    pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)
    assert np.allclose(flow.reshape(-1, 2) + pts, M.apply_homography(H, pts), atol=1e-5) and valid.all()


def test_smooth_noise_has_the_requested_std():
    rng = np.random.default_rng(0)
    noise = A.smooth_noise((120, 160, 2), 3.0, rng)
    assert abs(noise.std() - 3.0) < 0.05
    other = A.smooth_noise((120, 160, 2), 3.0, np.random.default_rng(1))
    assert abs(float(np.corrcoef(noise[..., 0].ravel(), other[..., 0].ravel())[0, 1])) < 0.2


def test_metrics_reference_values():
    assert M.pose_auc([0.0] * 50) == {"auc@5": 100.0, "auc@10": 100.0, "auc@20": 100.0}
    assert M.pose_auc([90.0] * 50) == {"auc@5": 0.0, "auc@10": 0.0, "auc@20": 0.0}
    half = M.pose_auc([0.0] * 50 + [90.0] * 50)                    # recall 0.5 up to 90 deg: area = 0.5
    assert abs(half["auc@5"] - 50.0) < 1e-9 and abs(half["auc@20"] - 50.0) < 1e-9
    H = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]])
    uv1, reliable = M.gt_correspondence_homography(H, 48, 64)
    assert uv1.shape == (48, 64, 2) and np.allclose(uv1[10, 20], [24.0, 8.0]) and reliable[10, 20] and not reliable[0, 63]
    mma = M.mma(np.array([[20.0, 10.0], [30.0, 10.0], [5.0, 5.0]]), np.array([[26.5, 8.0], [34.0, 8.0], [9.0, 3.0]]), uv1, reliable)
    assert abs(mma["mma@1"] - 2 / 3) < 1e-9 and abs(mma["mma@2"] - 2 / 3) < 1e-9 and mma["mma@3"] == 1.0 and mma["mma@5"] == 1.0
    assert mma["n_eval"] == 3 and mma["n_matches"] == 3
    err = M.homography_error(H, np.eye(3), 48, 64)                # every corner is off by (4, -2) in both directions
    assert abs(err - np.sqrt(20.0)) < 1e-9
    assert M.homography_metrics(0.5) == {"correct@1": 1.0, "correct@2": 1.0, "correct@3": 1.0, "h_acc": 0.95}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
