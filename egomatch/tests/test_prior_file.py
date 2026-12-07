"""Tests of the prior-file runner (run: python egomatch/tests/test_prior_file.py): the ego-motion estimates of an
external model must give exactly the rigid ego-flow of the pose and depth they hold, a ground-truth prior must score
zero in the decoupler metrics, and the format must tolerate a drive letter."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from egomatch import geometry as G  # noqa: E402
from egomatch.bench.arms import model_prior  # noqa: E402
from egomatch.bench.metrics import gt_correspondence  # noqa: E402
from egomatch.bench.pairs import Pair  # noqa: E402
from egomatch.bench.prior_file import PriorFileRunner  # noqa: E402


def _pair(h=48, w=64, seed=0):
    """A synthetic pair with a 20-degree in-plane roll: images, intrinsics, pose, depth of image 0."""
    rng = np.random.default_rng(seed)
    K = np.array([[55.0, 0.0, 31.5], [0.0, 50.0, 23.5], [0.0, 0.0, 1.0]])
    a, b, c = np.radians([4.0, -3.0, 20.0])
    R = np.array([[np.cos(c), -np.sin(c), 0.0], [np.sin(c), np.cos(c), 0.0], [0.0, 0.0, 1.0]])
    R = R @ np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
    R = R @ np.array([[np.cos(b), 0.0, np.sin(b)], [0.0, 1.0, 0.0], [-np.sin(b), 0.0, np.cos(b)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [0.30, -0.12, 0.20]
    d0 = rng.uniform(1.5, 2.5, (h, w)).astype(np.float32)
    image0 = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    image1 = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    return Pair(image0, image1, K.copy(), K.copy(), T, d0, None, None, "synthetic", {})


def _dump(folder, R, t, depth, conf, roll=0.0, method="fake", K0=None, K1=None):
    (folder / "geometry" / method / f"{roll:g}").mkdir(parents=True, exist_ok=True)
    arrays = {"R": np.asarray(R, np.float32), "t": np.asarray(t, np.float32), "depth": np.asarray(depth, np.float16),
              "conf": np.asarray(conf, np.float16)}
    arrays.update({k: v for k, v in (("K0", K0), ("K1", K1)) if v is not None})             # the intrinsics a model estimates itself
    np.savez_compressed(folder / "geometry" / method / f"{roll:g}" / "0.npz", **arrays)
    (folder / "pairs.jsonl").write_text(json.dumps({"roll": roll, "index": 0, "name": "synthetic"}) + "\n")


def test_stored_intrinsics_and_demo_confidence():
    """A model that stores its own intrinsics is unprojected with them (its pose and depth belong to that camera), and the
    confidence threshold of its demo leaves the uncertain pixels out of the flow mask."""
    pair = _pair(seed=5)
    R, t = pair.T_0to1[:3, :3], pair.T_0to1[:3, 3]
    K0, K1 = pair.K0.copy(), pair.K1.copy()
    K0[0, 0] *= 1.3
    K1[1, 1] *= 0.8
    conf = np.full(pair.depth0.shape, 4.0, np.float32)
    conf[:, 40:] = 1.0
    with tempfile.TemporaryDirectory() as tmp:
        _dump(Path(tmp), R, t, pair.depth0, conf, K0=K0, K1=K1)
        est = PriorFileRunner(tmp, "fake").run(pair, 0.0)                     # "fake" has no demo threshold
        _dump(Path(tmp), R, t, pair.depth0, conf, method="mast3r")
        mas = PriorFileRunner(tmp, "mast3r").run(pair, 0.0)
        _dump(Path(tmp), R, t, pair.depth0, conf, method="vggt")
        vg = PriorFileRunner(tmp, "vggt").run(pair, 0.0)                       # VGGT: no confidence mask
    depth = torch.from_numpy(pair.depth0.astype(np.float16).astype(np.float32))[None]
    pose = [torch.from_numpy(x.astype(np.float32))[None] for x in (R, t)]
    own = [torch.from_numpy(x.astype(np.float32))[None] for x in (K0, K1)]
    flow, _, _ = G.flow_from_pose_depth(depth, *pose, *own)
    assert np.allclose(est["flow"], flow[0].permute(1, 2, 0).numpy(), atol=1e-3), "flow with the stored intrinsics"
    bench, _, _ = G.flow_from_pose_depth(depth, *pose, *[torch.from_numpy(x.astype(np.float32))[None] for x in (pair.K0, pair.K1)])
    assert np.abs(bench.numpy() - flow.numpy()).max() > 1.0, "the stored intrinsics must not be replaced by the benchmark's"
    assert est["valid"].all() and est["gate"] == 1.0
    assert not mas["valid"][:, 40:].any() and mas["valid"][:, :40].all() and abs(mas["gate"] - 40 / 64) < 1e-5, mas["gate"]
    assert vg["valid"].all() and vg["gate"] == 1.0


def test_exact_prior_is_the_rigid_flow():
    pair = _pair()
    R, t = pair.T_0to1[:3, :3], pair.T_0to1[:3, 3]
    with tempfile.TemporaryDirectory() as tmp:
        _dump(Path(tmp), R, t, pair.depth0, np.ones_like(pair.depth0))
        est = PriorFileRunner(tmp, "fake").run(pair, 0.0)
    depth = torch.from_numpy(pair.depth0.astype(np.float16).astype(np.float32))[None]        # the file stores float16
    flow, _, _ = G.flow_from_pose_depth(depth, *[torch.from_numpy(x.astype(np.float32))[None] for x in (R, t)],
                                        torch.from_numpy(pair.K0.astype(np.float32))[None], torch.from_numpy(pair.K1.astype(np.float32))[None])
    assert est["flow"].shape == pair.depth0.shape + (2,) and np.allclose(est["flow"], flow[0].permute(1, 2, 0).numpy(), atol=1e-3), "flow of the pose and depth"
    assert est["prior"].flow.shape == (1, 2) + pair.depth0.shape and torch.isfinite(est["prior"].Fmat).all() and est["gate"] == 1.0
    assert est["valid"].all() and model_prior(est, "bias_model_iso").flow.shape == est["prior"].flow.shape
    # the attention bias samples the flow and the tolerance map at the keypoints (what the adapters do)
    pts = torch.tensor([[[10.0, 12.0], [30.0, 40.0]]])
    target, sigma = model_prior(est, "bias_model_iso").target_and_sigma(pts)
    assert target.shape == (1, 2, 2) and torch.isfinite(sigma).all()
    bias = est["prior"].bias(pts, pts, 16.0)
    assert bias.shape == (1, 2, 2) and torch.isfinite(bias).all()
    assert np.allclose(est["rotation"], R, atol=1e-6) and np.allclose(est["translation"], t, atol=1e-5)


def test_metrics_of_a_ground_truth_prior_vanish():
    pair = _pair(seed=3)
    R, t = pair.T_0to1[:3, :3], pair.T_0to1[:3, 3]
    with tempfile.TemporaryDirectory() as tmp:
        _dump(Path(tmp), R, t, pair.depth0, np.ones_like(pair.depth0))
        est = PriorFileRunner(tmp, "fake").run(pair, 0.0)
        assert est["dec_rot_err"] < 1e-3 and abs(est["dec_roll_err"]) < 1e-3 and est["dec_dir_err"] < 1e-2 and est["dec_epe"] < 1e-2, est   # depth is stored as float16
        # a prior that is rolled by another 10 degrees: roll and rotation error follow, the translation direction does not
        r10 = np.radians(10.0)
        Rz = np.array([[np.cos(r10), -np.sin(r10), 0.0], [np.sin(r10), np.cos(r10), 0.0], [0.0, 0.0, 1.0]])
        _dump(Path(tmp), R @ Rz, t, pair.depth0, np.ones_like(pair.depth0), roll=10.0)
        rot = PriorFileRunner(tmp, "fake").run(pair, 10.0)
    # (the in-plane roll is a least-squares angle under anisotropic focal lengths, so it is only nearly additive)
    assert abs(rot["dec_rot_err"] - 10.0) < 1e-2 and abs(rot["dec_roll_err"] - 10.0) < 0.2 and rot["dec_dir_err"] < 1.0, rot
    # depth <= 0 marks pixels the model could not place: they are not warped and lower the gate
    depth = pair.depth0.copy()
    depth[:8] = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        _dump(Path(tmp), R, t, depth, np.ones_like(depth))
        est = PriorFileRunner(tmp, "fake").run(pair, 0.0)
    assert not est["valid"][:8].any() and est["valid"][8:].all() and abs(est["gate"] - 40 / 48) < 1e-5, est["gate"]
    # the rigid flow of a stored prior agrees with the correspondence the benchmark evaluates against
    uv1, reliable = gt_correspondence(pair.depth0.astype(np.float16).astype(np.float32), pair.K0, pair.K1, pair.T_0to1, pair.depth1)
    err = np.linalg.norm(est["flow"][8:] + np.stack(np.meshgrid(np.arange(64), np.arange(8, 48)), -1) - uv1[8:], axis=-1)[reliable[8:]]
    assert err.max() < 0.02, err.max()                                             # float16 depth: a few 1/100 px


def test_runs_on_the_cuda_device():
    """run_bench.py --prior builds the runner on the device of the matchers (cuda): the decoupler metrics must not mix a
    CPU tensor into the device tensors (2026-12-06: ``dec_roll_err`` did, and every *_model arm fell back to raw)."""
    if not torch.cuda.is_available():
        print("no CUDA device: skipped")
        return
    pair = _pair(seed=7)
    R, t = pair.T_0to1[:3, :3], pair.T_0to1[:3, 3]
    with tempfile.TemporaryDirectory() as tmp:
        _dump(Path(tmp), R, t, pair.depth0, np.ones_like(pair.depth0), roll=60.0)
        cpu = PriorFileRunner(tmp, "fake").run(pair, 60.0)
        gpu = PriorFileRunner(tmp, "fake", device="cuda").run(pair, 60.0)
    assert gpu["dec_rot_err"] < 1e-3 and abs(gpu["dec_roll_err"]) < 1e-3 and gpu["dec_epe"] < 1e-2, "metrics on cuda"
    assert np.allclose(cpu["flow"], gpu["flow"], atol=1e-2), "the same flow on both devices"


def test_spec_and_missing_pairs():
    pair = _pair()
    with tempfile.TemporaryDirectory() as tmp:
        _dump(Path(tmp), pair.T_0to1[:3, :3], pair.T_0to1[:3, 3], pair.depth0, np.ones_like(pair.depth0))
        runner = PriorFileRunner.from_spec(f"{tmp}:fake")                      # a drive letter survives the split
        assert runner.dump == Path(tmp) and runner.method == "fake" and runner.label == "fake_prior"
        try:
            runner.run(pair, 90.0)
            raised = False
        except KeyError:
            raised = True
        assert raised, "a roll without geometry must not pass silently"


if __name__ == "__main__":
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)):
        try:
            fn()
            print("PASS", name)
        except Exception as error:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("FAIL", name, type(error).__name__, error)
