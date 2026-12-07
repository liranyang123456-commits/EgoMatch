"""Benchmark pair loading for EgoMatch experiments: every benchmark yields ``Pair`` objects at one working size.

image0 / image1       RGB uint8 (H, W, 3) at the working size (both images are resized to it, aspect ratio ignored,
                      as the RoMa / DKM evaluation does); K0, K1, depth0, depth1, H_0to1 are scaled accordingly
name / tag            identifier of the pair and its group keys (scene, overlap, stride, sequence, ...)
K0, K1                (3, 3) intrinsics in working-size pixels
T_0to1                (4, 4): X_1 = T_0to1 @ X_0 (OpenCV camera axes)
depth0, depth1        (H, W) float32 in the same unit as the translation, 0 = invalid
H_0to1                (3, 3) homography p_1 ~ H @ p_0 (HPatches)
flow_0to1, valid      (H, W, 2) stored ground-truth flow p_1 = p_0 + flow(p_0) and its trustworthy pixels (EgoDeform,
                      where the tissue deforms and the rigid reprojection of depth0 is only the camera motion)
"""
from __future__ import annotations

import glob
import json
import os
import os.path as osp
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

cv2.setNumThreads(1)

TUM_INTRINSICS = {
    "freiburg1": [[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]],
    "freiburg2": [[520.9, 0.0, 325.1], [0.0, 521.0, 249.7], [0.0, 0.0, 1.0]],
    "freiburg3": [[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0]],
}


@dataclass
class Pair:
    image0: np.ndarray
    image1: np.ndarray
    K0: np.ndarray | None = None
    K1: np.ndarray | None = None
    T_0to1: np.ndarray | None = None
    depth0: np.ndarray | None = None
    depth1: np.ndarray | None = None
    H_0to1: np.ndarray | None = None
    name: str = ""
    tag: dict = field(default_factory=dict)
    flow_0to1: np.ndarray | None = None
    valid: np.ndarray | None = None

    @property
    def shape(self):
        return self.image0.shape[:2]


def _rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _depth_png(path, scale):
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return None if d is None else d.astype(np.float32) / scale


def scale_K(K, h0, w0, h1, w1):
    """Intrinsics after resizing (h0, w0) -> (h1, w1); pixel centres u' = s u + (s - 1) / 2."""
    sx, sy = w1 / w0, h1 / h0
    return np.array([[1.0, 0.0, (sx - 1) / 2], [0.0, 1.0, (sy - 1) / 2], [0.0, 0.0, 1.0]]) @ np.diag([sx, sy, 1.0]) @ np.asarray(K, np.float64)


def scale_H(H, h0, w0, h1, w1, h0b=None, w0b=None, h1b=None, w1b=None):
    """Homography p_1 ~ H p_0 after resizing image 0 (h0, w0)->(h1, w1) and image 1 likewise (defaults: same)."""
    h0b = h0 if h0b is None else h0b
    w0b = w0 if w0b is None else w0b
    h1b = h1 if h1b is None else h1b
    w1b = w1 if w1b is None else w1b
    S0, S1 = scale_K(np.eye(3), h0, w0, h1, w1), scale_K(np.eye(3), h0b, w0b, h1b, w1b)
    return S1 @ np.asarray(H, np.float64) @ np.linalg.inv(S0)


def make_pair(image0, image1, size, K0=None, K1=None, T=None, depth0=None, depth1=None, H=None, name="", tag=None):
    """Resize everything to ``size`` = (H, W)."""
    H_, W_ = size
    h0, w0 = image0.shape[:2]
    h1, w1 = image1.shape[:2]
    interp = (cv2.INTER_AREA if (h0 * w0 > H_ * W_) else cv2.INTER_LINEAR, cv2.INTER_AREA if (h1 * w1 > H_ * W_) else cv2.INTER_LINEAR)
    image0 = cv2.resize(image0, (W_, H_), interpolation=interp[0])
    image1 = cv2.resize(image1, (W_, H_), interpolation=interp[1])
    if K0 is not None:
        K0 = scale_K(K0, h0, w0, H_, W_)
    if K1 is not None:
        K1 = scale_K(K1, h1, w1, H_, W_)
    if H is not None:
        H = scale_H(H, h0, w0, H_, W_, h1, w1)
    if depth0 is not None:
        # depths may come at their own resolution (MegaDepth: the MVS image size): they cover the same field of view
        depth0 = cv2.resize(np.where(np.isfinite(depth0), depth0, 0).astype(np.float32), (W_, H_), interpolation=cv2.INTER_NEAREST)
    if depth1 is not None:
        depth1 = cv2.resize(np.where(np.isfinite(depth1), depth1, 0).astype(np.float32), (W_, H_), interpolation=cv2.INTER_NEAREST)
    return Pair(image0, image1, K0, K1, None if T is None else np.asarray(T, np.float64), depth0, depth1,
                None if H is None else np.asarray(H, np.float64), name, tag or {})


# ---------------------------------------------------------------------------
# HPatches
# ---------------------------------------------------------------------------

def hpairs(root, split="v", step=1):
    """(image0 path, image1 path, H_0to1) of the 116 sequences: split 'v' (viewpoint), 'i' (illumination) or 'all'."""
    base = osp.join(root, "hpatches-sequences-release")
    if not osp.isdir(base):
        base = root
    out = []
    for seq in sorted(glob.glob(osp.join(base, f"{split}_*")) if split != "all" else glob.glob(osp.join(base, "[vi]_*"))):
        seq = seq.rstrip("/")
        name = osp.basename(seq)
        for k in range(2, 7):
            H = np.loadtxt(osp.join(seq, f"H_1_{k}"))
            out.append((osp.join(seq, "1.ppm"), osp.join(seq, f"{k}.ppm"), H, name, k))
    return out[::step]


def _load_hpatches(job, size):
    p0, p1, H, name, k = job
    pair = make_pair(_rgb(p0), _rgb(p1), size, H=H, name=f"hpatches/{name}/{k}", tag={"seq": name, "type": name[0], "k": k})
    return pair


# ---------------------------------------------------------------------------
# MegaDepth-1500
# ---------------------------------------------------------------------------

def megadepth1500_jobs(index_dir, image_root, step=1):
    """One job per pair of the RoMa / LoFTR release: the index holds K and world-to-camera poses per image (the ScanNet
    poses are camera-to-world, so the two benchmarks compose their relative pose in opposite orders)."""
    jobs = []
    for npz in sorted(glob.glob(osp.join(index_dir, "*.npz"))):
        with open(npz, "rb") as f:
            head = f.read(2)
        with open(npz, "rb") as f:
            info = pickle.load(f) if head != b"PK" else dict(np.load(npz, allow_pickle=True))
        scene = osp.basename(npz).split("_")[0]
        for n, (pair, overlap, _) in enumerate(info["pair_infos"]):
            i, j = int(pair[0]), int(pair[1])
            name_i = osp.basename(info["image_paths"][i])
            name_j = osp.basename(info["image_paths"][j])
            jobs.append((scene, name_i, name_j, np.asarray(info["intrinsics"][i], np.float64), np.asarray(info["intrinsics"][j], np.float64),
                         np.asarray(info["poses"][i], np.float64), np.asarray(info["poses"][j], np.float64), float(overlap),
                         f"megadepth1500/{osp.basename(npz)[:-4]}/{n}"))
    return jobs[::step]


def _load_megadepth1500(job, image_root, size):
    scene, name_i, name_j, K0, K1, P0, P1, overlap, name = job
    stem = lambda n: n[:-4] if n.endswith(".jpg") else n  # noqa: E731
    image0 = _rgb(osp.join(image_root, "Undistorted_SfM", scene, "images", name_i))
    image1 = _rgb(osp.join(image_root, "Undistorted_SfM", scene, "images", name_j))
    import h5py
    def depth(name):
        p = osp.join(image_root, "Undistorted_SfM", scene, "depths", stem(name) + ".h5")
        if not osp.isfile(p):
            return None
        with h5py.File(p, "r") as h:
            return np.array(h["depth"]).astype(np.float32)
    d0, d1 = depth(name_i), depth(name_j)
    T = P1 @ np.linalg.inv(P0)                                  # world-to-camera poses, as in LoFTR: X_1 = P1 P0^-1 X_0
    return make_pair(image0, image1, size, K0, K1, T, d0, d1, name=name,
                     tag={"scene": scene, "overlap": overlap, "depth_size": None if d0 is None else list(d0.shape[:2])})


# ---------------------------------------------------------------------------
# ScanNet-1500
# ---------------------------------------------------------------------------

def scannet1500_jobs(index, step=1):
    with open(index, "rb") as f:
        head = f.read(2)
    data = pickle.load(open(index, "rb")) if head != b"PK" else dict(np.load(index, allow_pickle=True))
    names = np.asarray(data["name"])
    jobs = []
    for n, row in enumerate(names):
        scene, sub, a, b = (int(v) for v in row)
        jobs.append((f"scene{scene:04d}_{sub:02d}", a, b, f"scannet1500/{scene:04d}_{sub:02d}/{a}-{b}"))
    return jobs[::step]


def _load_scannet1500(job, image_root, size):
    scene, a, b, name = job
    folder = osp.join(image_root, scene)
    image0, image1 = _rgb(osp.join(folder, "color", f"{a}.jpg")), _rgb(osp.join(folder, "color", f"{b}.jpg"))
    depth0, depth1 = _depth_png(osp.join(folder, "depth", f"{a}.png"), 1000.0), _depth_png(osp.join(folder, "depth", f"{b}.png"), 1000.0)
    P0, P1 = np.loadtxt(osp.join(folder, "pose", f"{a}.txt")).reshape(4, 4), np.loadtxt(osp.join(folder, "pose", f"{b}.txt")).reshape(4, 4)
    K = np.loadtxt(osp.join(folder, "intrinsic", "intrinsic_color.txt"))[:3, :3]
    return make_pair(image0, image1, size, K, K, np.linalg.inv(P1) @ P0, depth0, depth1, name=name, tag={"scene": scene})


# ---------------------------------------------------------------------------
# TUM RGB-D / Bonn (rgb/, depth/, groundtruth.txt)
# ---------------------------------------------------------------------------

def _read_list(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                parts = line.split()
                out.append((float(parts[0]), parts[1:]))
    return out


def _quat_to_matrix(tx, ty, tz, qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                  [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                  [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [tx, ty, tz]
    return T


def tum_frames(root, max_time_diff=0.02, depth_scale=5000.0):
    rgb, depth, gt = _read_list(osp.join(root, "rgb.txt")), _read_list(osp.join(root, "depth.txt")), _read_list(osp.join(root, "groundtruth.txt"))
    depth_ts, gt_ts = np.array([d[0] for d in depth]), np.array([g[0] for g in gt])
    frames = []
    for ts, name in rgb:
        di, gi = int(np.argmin(np.abs(depth_ts - ts))), int(np.argmin(np.abs(gt_ts - ts)))
        if abs(depth_ts[di] - ts) > max_time_diff or abs(gt_ts[gi] - ts) > max_time_diff:
            continue
        tx, ty, tz, qx, qy, qz, qw = (float(v) for v in gt[gi][1])
        frames.append((osp.join(root, name[0]), osp.join(root, depth[di][1][0]), _quat_to_matrix(tx, ty, tz, qx, qy, qz, qw)))
    return frames


def tum_intrinsics(root):
    calib = osp.join(root, "intrinsics.txt")
    if osp.isfile(calib):
        return np.loadtxt(calib).reshape(-1)[:9].reshape(3, 3)
    low = root.lower()
    for key, K in TUM_INTRINSICS.items():
        if key in low:
            return np.array(K)
    raise FileNotFoundError(f"no intrinsics for {root} (provide intrinsics.txt)")


def tum_jobs(root, strides=(10, 25, 45), per_stride=None, seed=0):
    frames = tum_frames(root)
    K = tum_intrinsics(root)
    jobs, rng = [], np.random.default_rng(seed)
    for stride in strides:
        idx = np.arange(10, len(frames) - stride - 10)
        if per_stride and len(idx) > per_stride:
            idx = np.sort(rng.choice(idx, per_stride, replace=False))
        for i in idx:
            jobs.append((frames[i], frames[i + stride], K, stride, osp.basename(root.rstrip("/\\")), int(i)))
    return jobs


def _load_tum(job, size, depth_scale):
    (p0, d0p, T0), (p1, d1p, T1), K, stride, seq, i = job
    image0, image1 = _rgb(p0), _rgb(p1)
    depth0, depth1 = _depth_png(d0p, depth_scale), _depth_png(d1p, depth_scale)
    return make_pair(image0, image1, size, K, K, np.linalg.inv(T1) @ T0, depth0, depth1,
                     name=f"{seq}/{i}-{i + stride}", tag={"seq": seq, "stride": stride, "i": i})


SEVEN_SCENES_K = np.array([[585.0, 0.0, 320.0], [0.0, 585.0, 240.0], [0.0, 0.0, 1.0]])   # nominal Kinect intrinsics of 7-Scenes


def _pose7(path):
    """Camera-to-world pose of a 7-Scenes frame (16 numbers in one line); None where KinectFusion lost track (NaN)."""
    try:
        T = np.loadtxt(path, dtype=np.float64).reshape(4, 4)
    except (OSError, ValueError):
        return None
    return T if np.isfinite(T).all() else None


def seven_scenes_jobs(root, scenes=None, per_scene=100, seed=0):
    """Pairs of 7-Scenes (root/<scene>/seq-NN/frame-XXXXXX.*): per scene ``per_scene`` pairs sampled over all its
    sequences and strides of 1-25 frames, cameras at most 0.6 m and 40 deg apart, frames with a valid pose and a depth
    map only.  Depth and pose are KinectFusion's, i.e. not independent of each other."""
    jobs, rng = [], np.random.default_rng(seed)
    for scene in sorted(d for d in os.listdir(root) if osp.isdir(osp.join(root, d))):
        if scenes and not any(s in scene for s in scenes):
            continue
        candidates = []
        for seq in sorted(glob.glob(osp.join(root, scene, "seq-*"))):
            frames = sorted(f[:-10] for f in os.listdir(seq) if f.endswith(".color.png"))
            poses = [(f, _pose7(osp.join(seq, f + ".pose.txt"))) for f in frames]
            poses = [(f, T) for f, T in poses if T is not None and osp.isfile(osp.join(seq, f + ".depth.png"))]
            for a, (f0, T0) in enumerate(poses):
                for f1, T1 in poses[a + 1:]:
                    stride = int(f1[6:]) - int(f0[6:])
                    if stride > 25:
                        break
                    rel = np.linalg.inv(T1) @ T0
                    turn = np.degrees(np.arccos(np.clip((np.trace(rel[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
                    if np.linalg.norm(rel[:3, 3]) < 0.6 and turn < 40.0:
                        candidates.append((f0, T0, f1, T1, stride, int(f0[6:]), osp.basename(seq)))
        rng.shuffle(candidates)
        for f0, T0, f1, T1, stride, i, s in candidates[:per_scene]:
            folder = osp.join(root, scene, s)
            jobs.append(((osp.join(folder, f0 + ".color.png"), osp.join(folder, f0 + ".depth.png"), T0),
                         (osp.join(folder, f1 + ".color.png"), osp.join(folder, f1 + ".depth.png"), T1),
                         SEVEN_SCENES_K, stride, f"{scene}/{s}", i, {"scene": scene, "seq": f"{scene}/{s}", "stride": stride}))
    return jobs


def _kinect_depth(path):
    """7-Scenes depth map in metres; 65535 marks pixels without a reading."""
    d = _depth_png(path, 1000.0)
    return None if d is None else np.where(d >= 65.0, 0.0, d).astype(np.float32)


def _load_7scenes(job, size):
    (p0, d0p, T0), (p1, d1p, T1), K, stride, seq, i, tag = job
    image0, image1 = _rgb(p0), _rgb(p1)
    depth0, depth1 = _kinect_depth(d0p), _kinect_depth(d1p)
    return make_pair(image0, image1, size, K, K, np.linalg.inv(T1) @ T0, depth0, depth1,
                     name=f"{seq}/{i}-{i + stride}", tag=tag)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

# Working sizes follow the RoMa / DKM evaluation (both images resized, aspect ratio ignored) and are multiples
# of 32 for the dense matchers.  HPatches uses 544x720 instead of 540x720 for that reason.
# Bonn RGB-D Dynamic is deliberately absent: its ground-truth poses are not camera poses under any constant axis
# convention (tools/audit_data.py fails; image-estimated poses disagree by several degrees / centimetres).
BENCHMARKS = {
    "hpatches": dict(size=(544, 720)),
    "megadepth1500": dict(size=(840, 840)),
    "scannet1500": dict(size=(480, 640)),
    "tum": dict(size=(480, 640)),
    "7scenes": dict(size=(480, 640)),      # held-out indoor domain (never a training source), 700 pairs by default
    "egodeform": dict(size=(256, 320)),    # endoscopy simulation, held-out scenes, ground truth = chained observed flow
    "scared": dict(size=(512, 640)),       # real laparoscopy (SCARED), tracker poses + keyframe depth (tools/prep_scared.py)
}


def _load_hpatches_star(job_size):
    job, size = job_size
    return _load_hpatches(job, size)


def _load_megadepth1500_star(job_size_root):
    job, size, root = job_size_root
    return _load_megadepth1500(job, root, size)


def _load_scannet1500_star(job_size_root):
    job, size, root = job_size_root
    return _load_scannet1500(job, root, size)


def _load_tum_star(job_size_scale):
    job, size, scale = job_size_scale
    return _load_tum(job, size, scale)


def _load_7scenes_star(job_size):
    job, size = job_size
    return _load_7scenes(job, size)


# ---------------------------------------------------------------------------
# EgoDeform: the endoscopy simulation on the scenes that no training run sees
# ---------------------------------------------------------------------------
def egodeform_group(scene):
    """Family of an EgoDeform scene name (``camera_03_...`` -> ``camera``): the grouping of the paper's tables."""
    for key in ("camera_", "imaging_", "temporal_", "related_", "ambiguity_", "core_", "static_", "multi_", "tissue_"):
        if scene.startswith(key):
            return key[:-1]
    return "other"


def egodeform_jobs(root, gaps=(30, 45), per_sequence=6, seed=0):
    """Wide-baseline keyframe pairs of the held-out EgoDeform scenes (``root/<scene>/<version>/NNNNNN.npz``; a sequence
    of 64 steps, npz ``s`` joins frame ``s`` with frame ``s + 1``): ``per_sequence`` pairs per (scene, version) whose frame
    gap is drawn between ``gaps[0]`` and ``gaps[1]``, spread over the sequence.  The ground truth is the observed flow
    (camera + tissue) chained step by step, so the deformations count as correspondences."""
    from ..data import EGODEFORM_HOLDOUT
    rng, jobs = np.random.default_rng(seed), []
    for scene in EGODEFORM_HOLDOUT:
        for folder in sorted(d for d in glob.glob(osp.join(root, scene, "*")) if osp.isdir(d)):
            n = len(glob.glob(osp.join(folder, "*.npz")))
            if n < gaps[1] + 3:
                continue
            version = osp.basename(folder)
            for a in np.unique(np.linspace(0, n - gaps[1] - 2, per_sequence).round().astype(int)):
                b = int(a + rng.integers(gaps[0], gaps[1] + 1))
                jobs.append((root, scene, version, int(a), b, f"egodeform/{scene}/{version}/{a}-{b}",
                             {"scene": scene, "version": version, "group": egodeform_group(scene), "gap": b - int(a)}))
    return jobs


def _load_egodeform(job, size):
    root, scene, version, a, b, name, tag = job
    files = sorted(glob.glob(osp.join(root, scene, version, "*.npz")))
    with np.load(files[a]) as d:
        image0 = np.ascontiguousarray(d["image_k"][..., ::-1])
        K = d["intrinsic"].astype(np.float64)
        depth0 = d["depth_mm"].astype(np.float32)                    # millimetres, as the translation of T_relative
    with np.load(files[b]) as d:
        image1 = np.ascontiguousarray(d["image_k"][..., ::-1])
    if image0.shape[:2] != tuple(size):
        raise ValueError(f"EgoDeform images are {image0.shape[:2]}, the benchmark asks for {tuple(size)}")
    h, w = depth0.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x, y = gx.copy(), gy.copy()                                     # where the pixels of frame a are after s steps
    valid, T = np.ones((h, w), bool), np.eye(4)
    for s in range(a, b):                                           # chain the per-step observed flow (as the pilot did)
        with np.load(files[s]) as d:
            flow, visible = d["observed_flow_gt"].astype(np.float32), d["visible"].astype(np.uint8)
            T = d["T_relative"].astype(np.float64) @ T               # X_{s+1} = T_s X_s  ->  X_b = T X_a
        seen = cv2.remap(visible, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        fx = cv2.remap(flow[..., 0], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        fy = cv2.remap(flow[..., 1], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid &= (x >= 1) & (x < w - 2) & (y >= 1) & (y < h - 2) & seen
        x, y = x + fx, y + fy
    valid &= (x >= 1) & (x < w - 2) & (y >= 1) & (y < h - 2)
    flow = np.stack([x - gx, y - gy], -1).astype(np.float32)
    return Pair(image0, image1, K, K, T, depth0, None, None, name, tag, flow, valid)


def _load_egodeform_star(job_size):
    job, size = job_size
    return _load_egodeform(job, size)


# ---------------------------------------------------------------------------
# SCARED: real porcine laparoscopy (tools/prep_scared.py: tracker poses, structured-light depth of the keyframe)
# ---------------------------------------------------------------------------
def _rot_bin(deg):
    return "<3" if deg < 3 else ("3-8" if deg < 8 else ("8-15" if deg < 15 else ">=15"))


SCARED_MIN_GAIN = (0.10, 0.05)     # (sequence, pair): minimum relative drop of the photometric error under the GT warp


def scared_jobs(root, per_sequence=0, step=1):
    """The keyframe of every prepared sequence against its stored target frames (at most ``per_sequence`` of them,
    spread over the motion; 0 = all).  The ground truth is the keyframe depth moved through the tracker poses (world
    to camera, millimetres; the other frame has no depth, so occlusions are not detected).  Sequences and pairs are
    kept only where that warp lowers the photometric error by ``SCARED_MIN_GAIN``: the endoscope tracker slips
    sometimes, and its errors would then be counted as matching errors."""
    jobs = []
    for folder in sorted(d for d in glob.glob(osp.join(root, "*_*")) if osp.isfile(osp.join(d, "meta.json"))):
        with open(osp.join(folder, "meta.json")) as f:
            meta = json.load(f)
        order = sorted(meta["targets"], key=int)
        gain = {j: 1.0 - w / u for j, w, u in zip(order, meta["photometric"]["w2c_mm"], meta["photometric"]["unwarped"])
                if w is not None and u > 0}
        if not gain or np.median(list(gain.values())) < SCARED_MIN_GAIN[0]:
            continue
        targets = [j for j in order if gain.get(j, 0.0) >= SCARED_MIN_GAIN[1]]
        if per_sequence and len(targets) > per_sequence:
            targets = [targets[t] for t in np.unique(np.linspace(0, len(targets) - 1, per_sequence).round().astype(int))]
        poses = {j: np.asarray(v, np.float64) for j, v in meta["poses"].items()}
        k = str(meta["keyframe_index"])
        dataset = meta["sequence"].split("/")[0]
        for j in targets:
            info, T = meta["targets"][j], poses[j] @ np.linalg.inv(poses[k])
            T[:3, 3] /= 1000.0                                                     # millimetres -> metres, like the depth
            jobs.append((folder, j, np.asarray(meta["K"], np.float64), T,
                         f"scared/{meta['sequence']}/{meta['keyframe_index']}-{j}",
                         {"seq": meta["sequence"].replace("/", "_"), "dataset": dataset, "rot_bin": _rot_bin(info["rot_deg"]),
                          "frame_gap": abs(int(j) - int(k)), "gt_gain": round(gain[j], 3)}))
    return jobs[::step]


def _load_scared(job, size):
    folder, j, K, T, name, tag = job
    image0, image1 = _rgb(osp.join(folder, "keyframe.png")), _rgb(osp.join(folder, f"frame_{int(j):06d}.png"))
    depth0 = np.load(osp.join(folder, "depth.npy")).astype(np.float32)       # metres, 0 = invalid
    return make_pair(image0, image1, size, K, K, T, depth0, None, name=name, tag=tag)


def _load_scared_star(job_size):
    job, size = job_size
    return _load_scared(job, size)


def load_pairs(benchmark, root, size=None, step=1, max_pairs=None, workers=32, **kw):
    """All pairs of a benchmark at its working size (or ``size`` = (H, W)), loaded in parallel."""
    size = tuple(size or BENCHMARKS[benchmark]["size"])
    if benchmark == "hpatches":
        args = [(job, size) for job in hpairs(root, kw.get("split", "v"), step)]
        load = _load_hpatches_star
    elif benchmark == "megadepth1500":
        image_root = osp.join(root, "images", "megadepth_test_1500")
        args = [(job, size, image_root) for job in megadepth1500_jobs(osp.join(root, "index"), image_root, step)]
        load = _load_megadepth1500_star
    elif benchmark == "scannet1500":
        image_root = osp.join(root, "images", "scannet_test_1500")
        args = [(job, size, image_root) for job in scannet1500_jobs(osp.join(root, "index", "test.npz"), step)]
        load = _load_scannet1500_star
    elif benchmark == "tum":
        # every sequence folder under root (or only those containing one of kw["sequences"]), per_stride pairs
        # per stride (default 50): 150 pairs per sequence and stride set
        jobs = []
        for seq_dir in sorted(glob.glob(osp.join(root, "*"))):
            if osp.isdir(osp.join(seq_dir, "rgb")) and (not kw.get("sequences") or any(s in osp.basename(seq_dir) for s in kw["sequences"])):
                jobs += tum_jobs(seq_dir, kw.get("strides", (10, 25, 45)), kw.get("per_stride", 50), kw.get("seed", 0))
        args = [(job, size, 5000.0) for job in jobs]
        load = _load_tum_star
    elif benchmark == "7scenes":
        jobs = seven_scenes_jobs(root, kw.get("sequences"), kw.get("per_scene") or 100, kw.get("seed", 0))
        args = [(job, size) for job in jobs]
        load = _load_7scenes_star
    elif benchmark == "egodeform":
        jobs = egodeform_jobs(root, kw.get("gaps", (30, 45)), kw.get("per_scene") or 6, kw.get("seed", 0))[::step]
        args = [(job, size) for job in jobs]
        load = _load_egodeform_star
    elif benchmark == "scared":
        args = [(job, size) for job in scared_jobs(root, kw.get("per_scene") or 0, step)]
        load = _load_scared_star
    else:
        raise ValueError(f"unknown benchmark {benchmark}")
    if max_pairs:                                     # the job lists are strided by ``step`` already
        args = args[:max_pairs]
    if workers > 1 and len(args) > 8:
        with ProcessPoolExecutor(workers) as ex:
            pairs = list(ex.map(load, args, chunksize=4))
    else:
        pairs = [load(a) for a in args]
    return pairs
