"""End-to-end geometry checks of the data pipeline (run: python egomatch/tests/test_data.py)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from egomatch import data as D  # noqa: E402
from egomatch import geometry as G  # noqa: E402
from egomatch.data.augment import RollCamera  # noqa: E402
from egomatch.losses import make_targets  # noqa: E402


def _synthetic_item(H=240, W=320):
    rng = np.random.default_rng(0)
    K = np.array([[300.0, 0, W / 2], [0, 300.0, H / 2], [0, 0, 1]])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    depth0 = 1.2 + 0.3 * np.sin(xx / 40.0) * np.cos(yy / 35.0)
    depth0[:40, :50] = 0.0                                       # a depth hole
    R = cv2.Rodrigues(np.deg2rad(10.0) * np.array([0.3, 0.8, -0.5]) / np.linalg.norm([0.3, 0.8, -0.5]))[0]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [0.10, -0.05, 0.03]
    flow0, _, uv = G.flow_from_pose_depth(torch.from_numpy(depth0)[None], torch.from_numpy(R).float()[None],
                                          torch.from_numpy(T[:3, 3]).float()[None], torch.from_numpy(K).float()[None])
    inside = (uv[0, ..., 0] >= 0) & (uv[0, ..., 0] <= W - 1) & (uv[0, ..., 1] >= 0) & (uv[0, ..., 1] <= H - 1)
    valid0 = inside.numpy() & (depth0 > 0)
    image = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    item = D.build_item(image.copy(), image.copy(), K, K, T, depth0, np.zeros_like(depth0), H, W,
                        static0=np.ones((H, W), np.float32), flow_obs0=flow0[0].numpy(), source=0)
    item["valid0"] = valid0.astype(np.float32)
    return item


def test_canvas_resize_keeps_geometry_exact():
    """After resize + pad, the ego flow recomputed with the scaled intrinsics must equal the resized flow."""
    item = _synthetic_item(480, 640)
    resized = D.finalize(item)
    batch = D.collate([resized])
    targets = make_targets(batch)
    expected = item["flow_obs0"]
    # The canvas is half the size: the flow must be halved as well.
    got = targets["observed_flow"][0].numpy()
    assert got.shape == expected.shape
    assert np.abs(got - expected).max() < 1e-3


def test_roll_camera_keeps_ground_truth_consistent():
    """After rolling both cameras, the warped observed flow must equal the rigid flow recomputed from the new
    pose, depth and intrinsics: this validates T_0to1' = T_b T T_a^-1 and the flow re-mapping together."""
    np.random.seed(3)
    for _ in range(4):
        item = RollCamera(prob=1.0, max_angle=180.0)(_synthetic_item())
        batch = D.collate([D.finalize(item)])
        targets = make_targets(batch)
        valid = batch["valid0"][0].bool() & (batch["depth0"][0] > 0)
        valid = torch.from_numpy(cv2.erode(valid.numpy().astype(np.uint8), np.ones((7, 7), np.uint8))).bool()
        err = (targets["observed_flow"][0] - targets["ego_flow"][0]).norm(dim=0)[valid]
        assert err.numel() > 5000 and torch.quantile(err, 0.99).item() < 0.1, (err.numel(), torch.quantile(err, 0.99).item())


def test_roll_camera_changes_rotation_as_expected():
    item = _synthetic_item()
    before = item["T_0to1"].copy()
    theta_a, theta_b = 37.0, -122.0
    item = RollCamera(prob=1.0, max_angle=180.0)(item, angles=(theta_a, theta_b))
    Ra, Rb = (cv2.Rodrigues(np.deg2rad(a) * np.array([0, 0, 1.0]))[0] for a in (theta_a, theta_b))
    expected = np.eye(4)
    expected[:3, :3] = Rb @ before[:3, :3] @ Ra.T
    expected[:3, 3] = Rb @ before[:3, 3]
    assert np.abs(item["T_0to1"] - expected).max() < 1e-6
    # Starting from an identity pair, the relative roll is exactly theta_b - theta_a about the optical axis.
    flat = dict(item, T_0to1=np.eye(4))
    flat = RollCamera(prob=1.0)(flat, angles=(10.0, 95.0))
    expected_roll = cv2.Rodrigues(np.deg2rad(85.0) * np.array([0, 0, 1.0]))[0]
    assert np.abs(flat["T_0to1"][:3, :3] - expected_roll).max() < 1e-6


def test_view_augmentation_keeps_ground_truth_consistent():
    """Roll + scale + shift of both cameras: the warped observed flow equals the rigid flow recomputed from the new pose,
    depth and intrinsics; the intrinsics become K' = T(d) S(s) K and the content moves as F = K' K^-1 says.  Without the
    scale and the shift the intrinsics are untouched (the roll alone)."""
    np.random.seed(5)
    for _ in range(4):
        item = RollCamera(prob=1.0, max_angle=180.0, min_scale=0.6)(_synthetic_item())
        batch = D.collate([D.finalize(item)])
        targets = make_targets(batch)
        valid = batch["valid0"][0].bool() & (batch["depth0"][0] > 0)
        valid = torch.from_numpy(cv2.erode(valid.numpy().astype(np.uint8), np.ones((7, 7), np.uint8))).bool()
        err = (targets["observed_flow"][0] - targets["ego_flow"][0]).norm(dim=0)[valid]
        assert err.numel() > 2000 and torch.quantile(err, 0.99).item() < 0.15, (err.numel(), torch.quantile(err, 0.99).item())
    item = _synthetic_item()
    K = item["K0"].copy()
    rolled = RollCamera(prob=1.0, max_angle=180.0)(item)
    assert np.abs(rolled["K0"] - K).max() < 1e-9 and np.abs(rolled["K1"] - K).max() < 1e-9
    H, W = item["image0"].shape[:2]
    ramp = np.zeros((H, W, 3), np.uint8)
    ramp[..., 0], ramp[..., 1] = np.arange(W)[None, :], np.arange(H)[:, None]
    item = dict(_synthetic_item(), image0=ramp.copy())
    scale, shift = 0.8, np.array([12.0, -7.0])
    out = RollCamera(prob=0.0, min_scale=0.6)(item, angles=(0.0, 0.0), views=((scale, shift), (1.0, np.zeros(2))))
    Kn = out["K0"]
    assert np.allclose(Kn, [[scale * K[0, 0], scale * K[0, 1], scale * K[0, 2] + shift[0]],
                            [scale * K[1, 0], scale * K[1, 1], scale * K[1, 2] + shift[1]], [0, 0, 1]], atol=1e-9)
    assert np.allclose(out["K1"], K) and np.allclose(out["T_0to1"], item["T_0to1"])
    F = Kn @ np.linalg.inv(K)
    for x, y in ((60, 50), (150, 90), (230, 170)):
        p = F @ np.array([x, y, 1.0])
        px, py = float(p[0] / p[2]), float(p[1] / p[2])
        got = out["image0"][int(round(py)), int(round(px))].reshape(-1).astype(float)
        assert np.abs(got - [x, y, 0]).max() <= 2.0, ((x, y), (px, py), got)        # a ramp interpolates exactly
    # the shrunk content stays inside the canvas
    aug = RollCamera(prob=0.0, min_scale=0.7)
    for _ in range(6):
        out = aug(_synthetic_item(), angles=(0.0, 0.0))
        content = (out["valid0"] > 0.5).reshape(H, -1)
        rows, cols = np.nonzero(content.any(axis=1))[0], np.nonzero(content.any(axis=0))[0]
        assert len(rows) and rows[0] >= 0 and cols[0] >= 0
        assert out["K0"][0, 0] >= 0.7 * K[0, 0] - 1e-6 and out["K0"][0, 0] <= K[0, 0] + 1e-6
    try:
        RollCamera(prob=0.5, min_scale=1.2)
        raise AssertionError("a min_scale above 1 must be refused")
    except ValueError:
        pass
    print("PASS test_view_augmentation_keeps_ground_truth_consistent")


def test_stored_flow_and_identity_follow_the_views():
    """A source with its own flow under the camera view augmentation: the new flow of a pixel p' = F_a p must lead to
    F_b (p + flow(p)), and the identity flow must lead to F_b p; with a stored flow of zero every cell counts as staying
    put for the coarse loss (``identity_cells``), however far the views were shifted."""
    H, W = 240, 320
    rng = np.random.default_rng(3)
    K = np.array([[300.0, 0, W / 2], [0, 300.0, H / 2], [0, 0, 1.0]])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    flow = np.stack([4.0 + 0.02 * yy, -3.0 + 0.01 * xx]).astype(np.float32)                 # a smooth deformation in pixels
    image = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)

    def check(angles, views, stored):
        item = D.build_item(image, image, K, K, np.eye(4), np.ones((H, W), np.float32), np.zeros((H, W), np.float32), H, W,
                            flow_obs0=stored, source=1)
        item = RollCamera(1.0)(item, angles=angles, views=views)
        t = D.finalize(item)
        assert torch.isfinite(t["flow_obs0"]).all() and torch.isfinite(t["flow_id0"]).all()
        Ra, Rb = (np.array([[np.cos(np.deg2rad(a)), -np.sin(np.deg2rad(a)), 0.0], [np.sin(np.deg2rad(a)), np.cos(np.deg2rad(a)), 0.0], [0.0, 0.0, 1.0]])
                  for a in angles)
        Fa = np.asarray(t["K0"]) @ Ra @ np.linalg.inv(K)
        Fb = np.asarray(t["K1"]) @ Rb @ np.linalg.inv(K)
        worst_obs, worst_id, n = 0.0, 0.0, 0
        for _ in range(400):
            p = rng.uniform([30.0, 30.0], [W - 31.0, H - 31.0])
            step = np.zeros(2) if stored is None else np.stack([flow[0][int(p[1]), int(p[0])], flow[1][int(p[1]), int(p[0])]])
            q = p + step
            pa, qa, qb = _apply(Fa, p), _apply(Fa, q), _apply(Fb, q)
            if not (_inside(pa, H, W) and _inside(qa, H, W) and _inside(qb, H, W)):
                continue
            n += 1
            if stored is not None:                                     # without a stored flow the item carries zeros
                got = t["flow_obs0"][:, int(round(pa[1])), int(round(pa[0]))].numpy()
                worst_obs = max(worst_obs, float(np.linalg.norm(pa + got - qb)))
            got_id = t["flow_id0"][:, int(round(pa[1])), int(round(pa[0]))].numpy()
            worst_id = max(worst_id, float(np.linalg.norm(pa + got_id - _apply(Fb, p))))
        assert n > 100 and (stored is None or worst_obs < 1.0), (n, worst_obs)   # the stored flow leads to the moved target
        assert worst_id < 1.0, worst_id                               # the identity flow leads to the unmoved pixel
        batch = D.collate([t])
        targets = make_targets(batch)
        if stored is None:                                            # nothing moves: no cell may count as moving
            moved = torch.linalg.vector_norm(targets["target_cells"] - targets["identity_cells"], dim=-1)
            assert (moved[targets["cell_valid"] > 0.5].max() if (targets["cell_valid"] > 0.5).any() else 0.0) < 1.0
        from egomatch.losses import _coarse_matching_loss
        from egomatch.geometry import cell_centers
        pts = cell_centers(H // 16, W // 16, 16, torch.device("cpu")).flatten(0, 1)[None].expand(1, -1, -1)
        fake = torch.zeros(1, 1, (H // 16) * (W // 16), (H // 16) * (W // 16))
        valid = targets["cell_valid"].float()
        everything = _coarse_matching_loss(fake, targets["target_cells"], pts, valid, 16, "cell").item()
        moving = _coarse_matching_loss(fake, targets["target_cells"], pts, valid, 16, "cell", 4.0, targets["identity_cells"]).item()
        assert np.isfinite(everything) and everything > 0.0 and moving == 0.0, (everything, moving)   # nothing here moves 4 cells: the
        # third case shifts the views by 40 and 60 pixels, which the distance to the query's own cell in the canvas would count as motion

    check((20.0, -35.0), ((0.8, np.array([12.0, 5.0])), (0.9, np.array([3.0, 20.0]))), flow)
    check((0.0, 0.0), ((1.0, np.zeros(2)), (1.0, np.zeros(2))), flow)
    check((60.0, -10.0), ((0.75, np.array([40.0, 60.0])), (1.0, np.zeros(2))), None)      # None: a zero flow, nothing moves
    print("PASS test_stored_flow_and_identity_follow_the_views")


def _apply(F, p):
    x = F @ np.array([p[0], p[1], 1.0])
    return x[:2] / x[2]


def _inside(p, h, w):
    return 0.0 <= p[0] <= w - 1 and 0.0 <= p[1] <= h - 1


def test_data_spec_parses_posix_and_windows_roots():
    """The first colon belongs to the source name even when the root is an absolute POSIX path."""
    name, root, opts = D.parse_spec("megadepth:/data/md_train:index=/data/md_train/indices:min_overlap=0.3")
    assert (name, root, opts) == ("megadepth", "/data/md_train", {"index": "/data/md_train/indices", "min_overlap": "0.3"})
    name, root, opts = D.parse_spec("tum:/data/tum/rgbd_dataset_freiburg1_desk:gap=5,60")
    assert (name, root, opts) == ("tum", "/data/tum/rgbd_dataset_freiburg1_desk", {"gap": "5,60"})
    name, root, opts = D.parse_spec("megadepth:J:/data/md:index=J:/data/md/indices:scenes=0015,0022")
    assert (name, root, opts) == ("megadepth", "J:/data/md", {"index": "J:/data/md/indices", "scenes": "0015,0022"})
    for bad in ("megadepth=/data/md", "unknown:/data/x", "tum/data/x"):
        try:
            D.parse_spec(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad!r} should be rejected")


def test_pair_with_different_image_sizes():
    """MegaDepth photos of one pair have different sizes: both must land on one canvas with an exact ego flow
    and an invalid (zero depth, valid = 0) band where the smaller image is padded."""
    rng = np.random.default_rng(1)
    H0, W0, H1, W1 = 480, 640, 480, 720                       # scale 1.0 and 640 / 720 on a 512x640 canvas
    image0, image1 = rng.integers(0, 255, (H0, W0, 3), np.uint8), rng.integers(0, 255, (H1, W1, 3), np.uint8)
    K0 = np.array([[400.0, 0, W0 / 2], [0, 400.0, H0 / 2], [0, 0, 1]])
    K1 = np.array([[450.0, 0, W1 / 2], [0, 450.0, H1 / 2], [0, 0, 1]])
    yy, xx = np.mgrid[0:H0, 0:W0].astype(np.float32)
    depth0 = 2.0 + 0.4 * np.sin(xx / 50.0)
    depth0[:60] = 0.0
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.deg2rad(6.0) * np.array([0.2, 0.9, -0.3]) / np.linalg.norm([0.2, 0.9, -0.3]))[0]
    T[:3, 3] = [0.2, -0.1, 0.05]
    item = D.build_item(image0, image1, K0, K1, T, depth0, np.full((H1, W1), 2.0, np.float32), 512, 640)
    assert item["image0"].shape[:2] == (480, 640) and item["image1"].shape[:2] == (480, 640)
    # image 1 was resized by 640 / 720: 426 rows of content, 54 rows of padding marked invalid
    assert item["valid1"][:426].all() and not item["valid1"][427:].any()
    assert (item["depth1"][427:] == 0).all()
    batch = D.collate([D.finalize(item)])
    assert batch["image0"].shape[-2:] == (512, 640) and batch["image1"].shape[-2:] == (512, 640)
    assert not batch["valid1"][0, 480:].any() and not batch["valid0"][0, 480:].any()
    # ground-truth ego flow of the canvas item against the flow computed at full resolution and rescaled
    targets = make_targets(batch)
    s1 = 640 / W1
    flow_full, _, uv = G.flow_from_pose_depth(torch.from_numpy(depth0)[None], torch.from_numpy(T[:3, :3]).float()[None],
                                              torch.from_numpy(T[:3, 3]).float()[None], torch.from_numpy(K0).float()[None],
                                              torch.from_numpy(K1).float()[None])
    inside = (uv[0, ..., 0] >= 0) & (uv[0, ..., 0] <= W1 - 1) & (uv[0, ..., 1] >= 0) & (uv[0, ..., 1] <= H1 - 1)
    valid = inside.numpy() & (depth0 > 0) & (flow_full.norm(dim=1)[0].numpy() < 1e4)
    valid[:70] = False
    # image 1 is resized by (sx, sy) about the top-left corner, u' = s u + (s - 1) / 2 (sy follows the rounded size)
    sx, sy = 640 / W1, round(H1 * 640 / W1) / H1
    scale = torch.tensor([sx, sy]).float()[:, None, None]
    shift = torch.from_numpy(np.stack([xx, yy]).astype(np.float32)) * (scale - 1.0) + 0.5 * (scale - 1.0)
    expected = flow_full[0] * scale + shift
    err = (targets["ego_flow"][0, :, :480] - expected).norm(dim=0).numpy()[valid]
    assert err.size > 5000 and np.quantile(err, 0.99) < 0.05, (err.size, np.quantile(err, 0.99))


def test_targets_stay_finite_for_depthless_and_infinite_depth():
    """Simulation files without any depth and depth maps with infinite values must not poison the targets (this
    produced NaN weights after ~130 steps on the real data mixture)."""
    item = _synthetic_item()
    batch = D.collate([D.finalize(item)])
    depthless = {k: v.clone() for k, v in batch.items()}
    depthless["depth0"].zero_()
    infinite = {k: v.clone() for k, v in batch.items()}
    infinite["depth0"][0, 5, 7] = float("inf")
    stacked = {k: torch.cat([batch[k], depthless[k], infinite[k]]) for k in batch}
    targets = make_targets(stacked)
    for key, value in targets.items():
        if torch.is_tensor(value) and value.dtype.is_floating_point:
            assert torch.isfinite(value).all(), key
    # the depthless sample is flagged unusable, the healthy one keeps its supervision
    assert targets["valid_pose"].tolist()[1] == 0.0 and targets["valid_pose"][0] > 0.5
    assert targets["valid_ego"][0].any() and not targets["valid_ego"][1].any()

def test_mixed_pairs_interleave_covers_every_source():
    """The validation takes the first batches of the held-out sources in the order ``MixedPairs.interleave`` gives: round
    robin over the sources, so that a prefix holds pairs of every source (the plain concatenation validated MegaDepth only)."""
    mixed = D.MixedPairs([["a"] * 3, ["b"] * 5, []])
    order = mixed.interleave()
    assert order == [0, 3, 1, 4, 2, 5, 6, 7], order
    assert sorted(order) == list(range(len(mixed)))
    assert [mixed[i] for i in order] == ["a", "b", "a", "b", "a", "b", "b", "b"]
    assert D.MixedPairs([]).interleave() == []
    print("PASS test_mixed_pairs_interleave_covers_every_source")


def test_own_visibility_covers_the_canvas_and_follows_the_augmentation():
    """EgoDeform ships its own visibility.  It must cover the whole canvas (before 2026-12-05 23:30 only the top-left quarter
    of the image carried it) and be warped together with the image by the camera view augmentation (before: the un-augmented
    mask stayed where it was, so black borders of a rolled image were 'valid' with a zero flow)."""
    import tempfile
    rng = np.random.default_rng(1)
    h, w, H, W = 64, 80, 128, 160
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "scene" / "both"
        folder.mkdir(parents=True)
        np.savez(folder / "000.npz", image_k=rng.integers(30, 255, (h, w, 3), dtype=np.uint8),
                 image_next=rng.integers(30, 255, (h, w, 3), dtype=np.uint8), intrinsic=np.array([[40.0, 0, 40.0], [0, 40.0, 32.0], [0, 0, 1.0]]),
                 T_relative=np.eye(4), depth_mm=np.ones((h, w), np.float32), visible=(np.arange(w) >= 40)[None].repeat(h, 0).astype(np.float32),
                 observed_flow_gt=np.zeros((h, w, 2), np.float32))
        plain = D.EgoDeformPairDataset(tmp, out_hw=(H, W), scenes=["scene"], versions=("both",))[0]
        assert tuple(plain["valid0"].shape) == (H, W)
        assert plain["valid0"][:, :W // 2].sum() == 0 and plain["valid0"][:, W // 2:].mean() > 0.99       # the right half of the whole canvas
        rolled = D.EgoDeformPairDataset(tmp, out_hw=(H, W), scenes=["scene"], versions=("both",),
                                        augment=lambda item: RollCamera(1.0)(item, angles=(90.0, 90.0),
                                                                            views=((1.0, np.zeros(2)), (1.0, np.zeros(2)))))[0]
        valid = plain["valid0"] > 0.5
        rolled_valid = rolled["valid0"] > 0.5
        black = (rolled["image0"] - rolled["image0"].new_tensor([-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225]).view(3, 1, 1)).abs().amax(0) < 1e-4
        assert black[:, :8].all() and black[:, -8:].all(), "a 90-degree roll of a 160x128 canvas leaves black side borders"
        assert (rolled_valid & black).sum() == 0, int((rolled_valid & black).sum())                           # nothing valid on the black borders
        assert rolled_valid[:H // 2 - 2].sum() == 0 and rolled_valid[H // 2 + 2:].sum() > 0.7 * valid.sum()   # the right half is now the bottom half (a fifth of it leaves the frame)
    print("PASS test_own_visibility_covers_the_canvas_and_follows_the_augmentation")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
