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
    "bonn": [[542.822841, 0.0, 315.593520], [0.0, 542.576870, 237.756098], [0.0, 0.0, 1.0]],   # Bonn RGB-D Dynamic (ASUS Xtion Pro LIVE), as egomatch/data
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


def tum_jobs(root, strides=(10, 25, 45), per_stride=None, seed=0, pose_fix=None):
    frames = tum_frames(root)
    K = tum_intrinsics(root)
    jobs, rng = [], np.random.default_rng(seed)
    for stride in strides:
        idx = np.arange(10, len(frames) - stride - 10)
        if per_stride and len(idx) > per_stride:
            idx = np.sort(rng.choice(idx, per_stride, replace=False))
        for i in idx:
            f0, f1 = frames[i], frames[i + stride]
            if pose_fix is not None:                                  # Bonn: the file holds marker-body poses, see bonn_pose_fix
                f0, f1 = f0[:2] + (pose_fix @ f0[2] @ np.linalg.inv(pose_fix),), f1[:2] + (pose_fix @ f1[2] @ np.linalg.inv(pose_fix),)
            jobs.append((f0, f1, K, stride, osp.basename(root.rstrip("/\\")), int(i)))
    return jobs


def _load_tum(job, size, depth_scale):
    (p0, d0p, T0), (p1, d1p, T1), K, stride, seq, i = job
    image0, image1 = _rgb(p0), _rgb(p1)
    depth0, depth1 = _depth_png(d0p, depth_scale), _depth_png(d1p, depth_scale)
    return make_pair(image0, image1, size, K, K, np.linalg.inv(T1) @ T0, depth0, depth1,
                     name=f"{seq}/{i}-{i + stride}", tag={"seq": seq, "stride": stride, "i": i})


SEVEN_SCENES_K = np.array([[585.0, 0.0, 320.0], [0.0, 585.0, 240.0], [0.0, 0.0, 1.0]])   # nominal Kinect intrinsics of 7-Scenes


# Bonn RGB-D Dynamic: groundtruth.txt holds the pose of the Optitrack marker body, in the frame a buggy ROS node wrote.  The
# dataset page turns it into the camera pose with T_g = T_ROS T_0 T_ROS T_m (T_m = RGB-D sensor -> markers, its 3 x 3 block
# published with a scale of 1.06; https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/compute_global_transformation.py).
BONN_T_M = np.array([[1.0157, 0.1828, -0.2389, 0.0113], [0.0009, -0.8431, -0.6413, -0.0098],
                     [-0.3009, 0.6147, -0.8085, 0.0111], [0.0, 0.0, 0.0, 1.0]])
BONN_T_ROS = np.array([[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])   # its own inverse


def bonn_pose_fix():
    """X of Bonn's ground truth: a file pose P (body -> written frame) becomes C = X P X^-1, so that inv(C_1) @ C_0 is the
    motion from camera 0 to camera 1 (= T_m^-1 T_ROS P_1^-1 P_0 T_ROS T_m, the page's formula).  tools/zcode_check_bonn.py
    checks it on the data against the plain body poses."""
    U, _, Vt = np.linalg.svd(BONN_T_M[:3, :3])
    T_m = np.eye(4)
    T_m[:3, :3], T_m[:3, 3] = U @ Vt, BONN_T_M[:3, 3]
    return np.linalg.inv(T_m) @ BONN_T_ROS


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
# Bonn RGB-D Dynamic is read through bonn_pose_fix(): its file poses are Optitrack marker-body poses, which are no
# camera poses under any constant axis convention (that is what tools/audit_data.py found); the dataset page's
# transform turns them into camera poses (tools/zcode_check_bonn.py checks it on the data).
BENCHMARKS = {
    "hpatches": dict(size=(544, 720)),
    "megadepth1500": dict(size=(840, 840)),
    "scannet1500": dict(size=(480, 640)),
    "tum": dict(size=(480, 640)),
    "7scenes": dict(size=(480, 640)),      # held-out indoor domain (never a training source), 700 pairs by default
    "egodeform": dict(size=(256, 320)),    # endoscopy simulation, held-out scenes, ground truth = chained observed flow
    "scared": dict(size=(512, 640)),       # real laparoscopy (SCARED), tracker poses + keyframe depth (tools/prep_scared.py)
    "bonn": dict(size=(480, 640)),         # Bonn RGB-D Dynamic: TUM layout, a moving camera next to moving people / animals
    "stereomis": dict(size=(512, 640)),    # real porcine laparoscopy, robot poses, no depth (pose metrics only)
    "kitti": dict(size=(384, 1280)),       # driving car, GPS / IMU poses, no depth (pose metrics only); aspect kept (1226 x 370)
    "sintel": dict(size=(448, 1024)),      # rendered film, camera + characters move, stored flow (matching accuracy only)
    "yfcc": dict(size=(840, 840)),         # PhotoTourism: four landmark scenes, the standard 1000 pairs each (IMC-2020 archives)
    "c3vd": dict(size=(480, 640)),         # colonoscopy simulation, camera poses only (no depth in this copy); virtual pinhole view
}
DEPTH_SCALE = {"tum": 5000.0, "bonn": 5000.0}        # 16-bit depth PNG -> metres (Bonn: tools/zcode_check_bonn.py checks it)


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


def egodeform_jobs(root, gaps=(30, 45), per_sequence=6, seed=0, versions=None):
    """Wide-baseline keyframe pairs of the held-out EgoDeform scenes (``root/<scene>/<version>/NNNNNN.npz``; a sequence
    of 64 steps, npz ``s`` joins frame ``s`` with frame ``s + 1``): ``per_sequence`` pairs per (scene, version) whose frame
    gap is drawn between ``gaps[0]`` and ``gaps[1]``, spread over the sequence.  The ground truth is the observed flow
    (camera + tissue) chained step by step, so the deformations count as correspondences.  ``versions`` keeps only the
    motion versions whose folder name contains one of them (camera_only / tissue_only / both); the pairs are drawn for
    every folder either way, so the runs of the single versions add up to the run of all of them."""
    from ..data import EGODEFORM_HOLDOUT
    rng, jobs = np.random.default_rng(seed), []
    for scene in EGODEFORM_HOLDOUT:
        for folder in sorted(d for d in glob.glob(osp.join(root, scene, "*")) if osp.isdir(d)):
            version = osp.basename(folder)
            keep = not versions or any(v in version for v in versions)
            n = len(glob.glob(osp.join(folder, "*.npz")))
            if n < gaps[1] + 3:
                continue
            for a in np.unique(np.linspace(0, n - gaps[1] - 2, per_sequence).round().astype(int)):
                b = int(a + rng.integers(gaps[0], gaps[1] + 1))
                if keep:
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


# ---------------------------------------------------------------------------
# StereoMIS (Hayoz et al., IPCAI 2023): real porcine laparoscopy, da Vinci Xi.  The endoscope poses come from the robot
# kinematics; there is no depth, so the benchmark reports the relative pose only (no matching accuracy).
# ---------------------------------------------------------------------------
STEREO_MIS_SCALE = 0.5      # the tracking frames are 640x512; the calibration file is written for 1280x1024
STEREO_MIS_POSE = "wc"      # a file pose is the camera-to-world pose: X_1 = inv(P_1) P_0 X_0   (zcode_check_stereomis.py checks it)
STEREO_MIS_FIX = None       # or a constant 4x4 change of the camera axes X: T_0to1 = X inv(P_1) P_0 X^-1
STEREO_MIS_SEQUENCES = ("P2_0", "P2_1", "P2_2")   # the tracking sequences whose ground truth moves at the rate of the images
# (zcode_check_stereomis.py, 2026-12-11: P2_6's poses do not -- ratio 0.7 --, P1_1 / P3_1 / P3_2 barely move: 1.6 / 1.05 / 0.94 on few pairs)


def stereomis_calibration(root, calib_root, seq, scale=STEREO_MIS_SCALE):
    """Intrinsics of the left camera at the tracking frames' size.  The file is <P1|P2_k|P3>/StereoCalibration.ini of the
    full release (``calib_root``; a sequence P2_3 reads P2_3, P1_1 reads P1, P3_2 reads P3), or <seq>/StereoCalibration.ini
    under the tracking root when no calibration root is given."""
    prefix = seq.split("_")[0]
    for path in (None if calib_root is None else osp.join(calib_root, prefix, "StereoCalibration.ini"),
                 None if calib_root is None else osp.join(calib_root, seq, "StereoCalibration.ini"),
                 osp.join(root, seq, "StereoCalibration.ini"), osp.join(root, prefix, "StereoCalibration.ini")):
        if path is not None and osp.isfile(path):
            section, left = None, {}
            for line in open(path):
                line = line.strip()
                if line.startswith("["):
                    section = line.strip("[]").strip().lower()
                elif "=" in line and section == "stereoleft":
                    key, value = line.split("=")
                    left[key.strip()] = float(value)
            K = np.diag([left["fc_x"], left["fc_y"], 1.0])
            K[0, 2], K[1, 2] = left["cc_x"], left["cc_y"]
            w, h = left.get("res_x", 1280.0), left.get("res_y", 1024.0)
            return scale_K(K, int(h), int(w), int(round(h * scale)), int(round(w * scale)))
    raise FileNotFoundError(f"no StereoCalibration.ini for {seq} (calibration root {calib_root}, tracking root {root})")


def stereomis_frames(root):
    """(id, path of the left frame, file pose) of the tracked frames that have both, ids ascending."""
    poses = {}
    for line in open(osp.join(root, "groundtruth.txt")):
        parts = line.split()
        if len(parts) == 8 and not line.startswith("#"):
            poses[int(parts[0])] = _quat_to_matrix(*(float(v) for v in parts[1:]))
    out = []
    for path in sorted(glob.glob(osp.join(root, "video_frames", "*l.png"))):
        i = int(osp.basename(path)[:6])
        if i in poses:
            out.append((i, path, poses[i]))
    return out


def stereomis_pose(P0, P1, convention=None, fix="default"):
    """Motion from camera 0 to camera 1 (X_1 = T_0to1 X_0) of two file poses.  ``fix``: "default" applies STEREO_MIS_FIX,
    None applies no change of camera axes, a 4x4 matrix applies that one."""
    inv = np.linalg.inv
    rel = inv(P1) @ P0 if (convention or STEREO_MIS_POSE) == "wc" else P1 @ inv(P0)
    X = STEREO_MIS_FIX if isinstance(fix, str) else fix
    return rel if X is None else X @ rel @ inv(X)


def stereomis_jobs(root, calib_root, gaps=(10, 25, 45), per_gap=50, seed=0):
    """Pairs (i, i + gap) of every tracking sequence under ``root``: ``per_gap`` pairs per frame gap, spread over the
    sequence (the same stride sets as TUM / Bonn; a tracked frame is about 0.2 s)."""
    jobs, rng = [], np.random.default_rng(seed)
    for seq_dir in sorted(d for d in glob.glob(osp.join(root, "*")) if osp.isdir(osp.join(d, "video_frames"))):
        seq = osp.basename(seq_dir.rstrip("/\\"))
        frames = stereomis_frames(seq_dir)
        K = stereomis_calibration(root, calib_root, seq)
        for gap in gaps:
            idx = np.arange(5, len(frames) - gap - 5)
            if per_gap and len(idx) > per_gap:
                idx = np.sort(rng.choice(idx, per_gap, replace=False))
            for i in idx:
                a, b = frames[i], frames[i + gap]
                T = stereomis_pose(a[2], b[2])
                turn = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
                jobs.append((a[1], b[1], K, T, gap, seq, int(a[0]), int(b[0]), _rot_bin(turn), float(np.linalg.norm(T[:3, 3]))))
    return jobs


def _load_stereomis(job, size):
    p0, p1, K, T, gap, seq, i0, i1, rot_bin, baseline = job
    return make_pair(_rgb(p0), _rgb(p1), size, K, K, T, name=f"stereomis/{seq}/{i0:06d}-{i1:06d}",
                     tag={"seq": seq, "stride": gap, "rot_bin": rot_bin, "baseline_mm": 1000.0 * baseline})


def _load_stereomis_star(job_size):
    job, size = job_size
    return _load_stereomis(job, size)


# ---------------------------------------------------------------------------
# KITTI odometry (Geiger et al., CVPR 2011): street scenes from a driving car; ground-truth poses of camera 0 of sequences
# 00-10 (RTK-GPS / IMU).  This copy has no depth (the Velodyne archive is 85 GB): the benchmark reports the relative pose only.
# It is nobody's training data here -- the clean outdoor counterpart of MegaDepth-1500 (whose two scenes are also the
# scenes the decoupler's MegaDepth training pairs were made of).
# ---------------------------------------------------------------------------
KITTI_SEQUENCES = ("00", "03", "06", "08", "10")     # slow or turning drives: wide baselines that are still matchable


def kitti_root(root):
    """The folder that holds sequences/ and poses/ (the archives extract into <root>/dataset)."""
    for r in (root, osp.join(root, "dataset")):
        if osp.isdir(osp.join(r, "sequences")):
            return r
    raise FileNotFoundError(f"no sequences/ under {root} or {root}/dataset")


def kitti_calibration(root, seq):
    """Intrinsics of camera 0: the 3x3 block of P0 (camera 0 is the reference camera, so P0 = K [I | 0])."""
    for line in open(osp.join(kitti_root(root), "sequences", seq, "calib.txt")):
        if line.startswith("P0:"):
            return np.array([float(v) for v in line.split()[1:]]).reshape(3, 4)[:3, :3]
    raise FileNotFoundError(f"no P0 in the calibration of sequence {seq}")


def kitti_poses(root, seq):
    """Camera-to-world poses of camera 0 (N, 4, 4), in the frame of the sequence's first pose."""
    M = np.loadtxt(osp.join(kitti_root(root), "poses", f"{seq}.txt")).reshape(-1, 3, 4)
    out = np.tile(np.eye(4), (len(M), 1, 1))
    out[:, :3, :] = M
    return out


def _turn(T):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(T)[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))


def kitti_jobs(root, sequences=KITTI_SEQUENCES, strides=(5, 15), per_stride=50, min_baseline=0.3, max_baseline=6.0,
               max_turn=20.0, seed=0):
    """Pairs (i, i + stride) per sequence and stride: ``per_stride`` pairs sampled among the frames whose ground-truth motion
    is a real baseline but not hopeless (baseline within ``min_baseline`` .. ``max_baseline`` metres, turn <= ``max_turn``)."""
    jobs, rng = [], np.random.default_rng(seed)
    for seq in sequences:
        poses, K = kitti_poses(root, seq), kitti_calibration(root, seq)
        folder = osp.join(kitti_root(root), "sequences", seq, "image_0")
        n = len(glob.glob(osp.join(folder, "*.png")))
        for stride in strides:
            fit = []
            for i in range(n - stride):
                T = np.linalg.inv(poses[i + stride]) @ poses[i]
                if min_baseline <= np.linalg.norm(T[:3, 3]) <= max_baseline and _turn(T) <= max_turn:
                    fit.append(i)
            pick = np.sort(rng.choice(fit, min(per_stride, len(fit)), replace=False)) if fit else []
            for i in pick:
                T = np.linalg.inv(poses[i + int(stride)]) @ poses[i]
                jobs.append((osp.join(folder, f"{i:06d}.png"), osp.join(folder, f"{i + int(stride):06d}.png"), K, T, int(stride), seq, int(i),
                             _rot_bin(_turn(T))))
    return jobs


def _load_kitti(job, size):
    p0, p1, K, T, stride, seq, i, rot_bin = job
    return make_pair(_rgb(p0), _rgb(p1), size, K, K, T, name=f"kitti/{seq}/{i:06d}-{i + stride:06d}",
                     tag={"seq": seq, "stride": stride, "rot_bin": rot_bin, "baseline_m": round(float(np.linalg.norm(T[:3, 3])), 2)})


def _load_kitti_star(job_size):
    job, size = job_size
    return _load_kitti(job, size)


# ---------------------------------------------------------------------------
# MPI Sintel (Butler et al., ECCV 2012): a rendered film -- a moving camera next to moving characters -- with a stored
# point-to-point ground truth: the optical flow from every training frame to the next one, with an occlusion mask per frame.
# The public counterpart of the endoscopy simulation for "the camera AND the scene objects move".  The scene is non-rigid,
# so there is no pose to evaluate: the benchmark reports the matching accuracy against the flow only.
# ---------------------------------------------------------------------------
SINTEL_PASSES = ("clean", "final")        # the clean pass and the final pass (motion blur, atmosphere)
SINTEL_OCCLUSION = ("occlusions", "occlusion")     # the release names the folder "occlusions"


def sintel_root(root):
    """The folder that holds training/ (the archive extracts into training/ and test/)."""
    for r in (root, osp.join(root, "extracted"), osp.join(root, "MPI-Sintel-complete")):
        if osp.isdir(osp.join(r, "training")):
            return r
    raise FileNotFoundError(f"no training/ under {root}, {root}/extracted or {root}/MPI-Sintel-complete")


def _sintel_file(base, folders, scene, k, ext):
    """A per-frame file of a sequence: the release keeps one folder per sequence (training/flow/<scene>/frame_0007.flo,
    training/occlusions/<scene>/frame_0007.png, training/invalid/...); a flat layout (<folder>/<scene>_0007.<ext>) is read
    too.  The first folder of ``folders`` that exists is used."""
    for folder in folders:
        for p in (osp.join(base, folder, scene, f"frame_{k:04d}{ext}"), osp.join(base, folder, f"{scene}_{k:04d}{ext}")):
            if osp.isfile(p):
                return p
    return osp.join(base, folders[0], scene, f"frame_{k:04d}{ext}")


def read_flo(path):
    """Middlebury .flo: (H, W, 2) float32, the flow of every pixel to where it is seen in the next frame."""
    with open(path, "rb") as f:
        magic = np.fromfile(f, np.float32, 1)
        if magic[0] != 202021.25:
            raise ValueError(f"{path} is no .flo file")
        w, h = (int(v) for v in np.fromfile(f, np.int32, 2))
        return np.fromfile(f, np.float32, 2 * w * h).reshape(h, w, 2)


def sintel_scenes(root, pass_):
    """Sequences of a pass: the folders with frame_XXXX.png, and their frame counts."""
    out = []
    for d in sorted(glob.glob(osp.join(sintel_root(root), "training", pass_, "*"))):
        n = len(glob.glob(osp.join(d, "frame_*.png")))
        if osp.isdir(d) and n >= 2:
            out.append((osp.basename(d), n))
    return out


def sintel_jobs(root, passes=SINTEL_PASSES, sequences=None, gaps=(1,), per_sequence=0, seed=0):
    """Pairs (i, i + gap) of every sequence of every pass (or ``per_sequence`` sampled ones): the ground truth is the
    chain of the per-frame flows i -> i+1 -> ... -> i+gap with the occlusion masks on the way.  Sintel numbers its frames
    and its flow files from 1: flow/<scene>/frame_0007.flo takes frame 7 to frame 8."""
    jobs, rng = [], np.random.default_rng(seed)
    for pass_ in passes:
        for scene, n in sintel_scenes(root, pass_):
            if sequences and not any(s in scene for s in sequences):
                continue
            for gap in gaps:
                cand = list(range(1, n - gap + 1))
                if per_sequence and len(cand) > per_sequence:
                    cand = sorted(rng.choice(cand, per_sequence, replace=False).tolist())
                jobs += [(root, pass_, scene, int(i), int(i + gap), f"sintel/{pass_}/{scene}/{i:04d}-{i + gap:04d}") for i in cand]
    return jobs


def _load_sintel(job, size):
    root, pass_, scene, i, j, name = job
    base = osp.join(sintel_root(root), "training")
    frame = lambda k: _rgb(osp.join(base, pass_, scene, f"frame_{k:04d}.png"))  # noqa: E731
    image0, image1 = frame(i), frame(j)
    h, w = image0.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x, y = gx.copy(), gy.copy()                                     # where the pixels of frame i are after the steps
    valid = np.ones((h, w), bool)
    for s in range(i, j):                                           # chain the per-frame flow, as _load_egodeform does
        flow = read_flo(_sintel_file(base, ("flow",), scene, s, ".flo"))
        seen = cv2.imread(_sintel_file(base, SINTEL_OCCLUSION, scene, s, ".png"), cv2.IMREAD_UNCHANGED) == 0      # 0 = visible
        bad = _sintel_file(base, ("invalid",), scene, s, ".png")
        if osp.isfile(bad):                                          # pixels the flow does not project correctly (e.g. out of the next frame)
            seen &= cv2.imread(bad, cv2.IMREAD_UNCHANGED) == 0
        seen = cv2.remap(seen.astype(np.uint8), x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        fx = cv2.remap(flow[..., 0], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        fy = cv2.remap(flow[..., 1], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid &= (x >= 1) & (x < w - 2) & (y >= 1) & (y < h - 2) & seen
        x, y = x + fx, y + fy
    valid &= (x >= 1) & (x < w - 2) & (y >= 1) & (y < h - 2)
    flow = np.stack([x - gx, y - gy], -1).astype(np.float32)
    pair = make_pair(image0, image1, size, name=name, tag={"seq": scene, "pass": pass_, "gap": j - i})
    H_, W_ = pair.image0.shape[:2]
    pair.flow_0to1 = cv2.resize(flow, (W_, H_), interpolation=cv2.INTER_LINEAR) * np.array([W_ / w, H_ / h], np.float32)
    pair.valid = cv2.resize(valid.astype(np.uint8), (W_, H_), interpolation=cv2.INTER_NEAREST) > 0
    return pair


def _load_sintel_star(job_size):
    job, size = job_size
    return _load_sintel(job, size)


# ---------------------------------------------------------------------------
# C3VD (Bobrow et al., ECCV 2022): photorealistic colonoscopy simulation with the pose of every rendered frame.  This copy
# holds rgb/NNNN.png (1350x1080) and pose.txt only -- no depth, no flow -- so the benchmark reports the relative pose.
# The camera is the Scaramuzza omnidirectional model of the release (utils/exampleDataLoader.py): z(rho) is a falling
# polynomial, the fisheye sees about 126 x 91 degrees inside its 1350x1080 frame.  A pose line is 16 comma-separated numbers whose reshape(4, 4) carries the translation in its LAST
# row: points are row vectors there (X_cam = X_world M), so the camera-to-world matrix of the usual column convention is its
# TRANSPOSE (tools/zcode_check_c3vd.py checks it on the data).  Every frame is undistorted into one virtual pinhole view.
# ---------------------------------------------------------------------------
C3VD_INTRINSICS = dict(width=1350, height=1080, cx=678.544839263292, cy=542.975887548343, a0=769.243600037458,
                       a2=-0.000812770624150226, a3=6.25674244578925e-07, a4=-1.19662182144280e-09,
                       c=0.999986882249990, d=0.00288273829525059, e=-0.00296316513429569)
C3VD_OUT = (640, 480)                 # the virtual pinhole view (width, height)
C3VD_FOV_DEG = 90.0                   # its horizontal field of view: the model's z(rho) falls to zero at rho ~ 830 px, i.e. the
                                      # fisheye sees about 126 x 91 degrees inside its 1350x1080 frame; the view stays well inside
C3VD_POSE = "transpose"               # a file matrix maps world to camera for row vectors: camera-to-world = its transpose
# The seven sequences whose pose file is in step with its frames (results/supervision/audit/c3vd_sync_probe.py, 2026-12-11:
# motion read off the frames against the pose step, Spearman +0.44 ... +0.89 at lag 0).  Left out: c1_transverse1_t4_v4 (-0.08)
# and c2_cecum_t1_v4 (+0.31, best at lag +9) -- their poses do not belong to the frames that way.  The poses of this copy are
# still too coarse for a pose comparison on every sequence (tools/zcode_check_c3vd_dense.py); the roll recovery, whose ground
# truth is the synthetic roll, is the clean reading.
C3VD_SEQUENCES = ("c1_ascending_t4_v4", "c1_cecum_t1_v4", "c1_descending_t4_v4", "c1_sigmoid1_t4_v4", "c1_sigmoid2_t4_v4",
                  "c1_transverse1_t1_v4", "c2_transverse1_t1_v4")
C3VD_MIN_BASELINE_MM = 3.0            # poses in mm; less is a few hundredths of a millimetre in most sequences
_C3VD_MAPS = {}


def c3vd_sequences(root):
    """The sequence folders that have both rgb/ and pose.txt."""
    return sorted(d for d in glob.glob(osp.join(root, "*")) if osp.isdir(osp.join(d, "rgb")) and osp.isfile(osp.join(d, "pose.txt")))


def c3vd_poses(root, seq):
    """(N, 4, 4) camera-to-world poses of the frames 0..N-1 (one line per frame, 16 numbers)."""
    mats = [np.array([float(v) for v in line.split(",")]).reshape(4, 4) for line in open(osp.join(root, seq, "pose.txt")) if line.strip()]
    return np.array([m.T for m in mats]) if C3VD_POSE == "transpose" else np.array(mats)


def c3vd_K(out=C3VD_OUT, fov=C3VD_FOV_DEG):
    """Intrinsics of the virtual pinhole view: the principal point at its centre, the focal from its horizontal field of view."""
    f = (out[0] / 2) / np.tan(np.radians(fov) / 2)
    return np.array([[f, 0.0, (out[0] - 1) / 2], [0.0, f, (out[1] - 1) / 2], [0.0, 0.0, 1.0]])


def c3vd_maps(out=C3VD_OUT, intr=C3VD_INTRINSICS, fov=C3VD_FOV_DEG):
    """(map_x, map_y): where every pixel of the virtual pinhole view lies in the fisheye frame (cached).  A pixel of the view
    is the direction (dx, dy, 1); in the Scaramuzza model the direction (uvpp, z(rho)) with rho = |uvpp| and z = a0 + a2 rho^2 +
    a3 rho^3 + a4 rho^4, so rho / z(rho) = sqrt(dx^2 + dy^2): a table over rho inverts it (z falls to zero near 830 px)."""
    key = (tuple(out), tuple(sorted(intr.items())), fov)
    if key in _C3VD_MAPS:
        return _C3VD_MAPS[key]
    K = c3vd_K(out, fov)
    gx, gy = np.meshgrid(np.arange(out[0], dtype=np.float64), np.arange(out[1], dtype=np.float64))
    dx, dy = (gx - K[0, 2]) / K[0, 0], (gy - K[1, 2]) / K[1, 1]
    tan_phi = np.sqrt(dx ** 2 + dy ** 2)
    rho = np.linspace(0.0, 1000.0, 10001)
    z = intr["a0"] + intr["a2"] * rho ** 2 + intr["a3"] * rho ** 3 + intr["a4"] * rho ** 4
    keep = z > 1.0                                         # beyond that the model has no direction left (the frame's corners)
    table = np.maximum.accumulate((rho / z)[keep])
    r = np.interp(tan_phi, table, rho[keep])
    scale = np.divide(r, tan_phi, out=np.full_like(r, intr["a0"]), where=tan_phi > 1e-12)   # uvpp = (dx, dy) z(rho) = (dx, dy) rho / tan
    stretch = np.array([[intr["c"], intr["d"]], [intr["e"], 1.0]])
    uvp = np.stack([dx * scale, dy * scale], -1) @ stretch.T                          # the model's inverse stretch matrix
    maps = ((uvp[..., 0] + intr["cx"]).astype(np.float32), (uvp[..., 1] + intr["cy"]).astype(np.float32))
    _C3VD_MAPS[key] = maps
    return maps


def c3vd_frame(root, seq, i, out=C3VD_OUT):
    """Frame ``i`` of a sequence, undistorted into the virtual pinhole view."""
    image = _rgb(osp.join(root, seq, "rgb", f"{i:04d}.png"))
    map_x, map_y = c3vd_maps(out)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def c3vd_jobs(root, sequences=None, gaps=(10, 25, 45), per_gap=50, seed=0, min_baseline=0.0):
    """Pairs (i, i + gap) of every sequence: ``per_gap`` pairs per frame gap, spread over the sequence (the stride sets of TUM);
    with ``min_baseline`` only pairs whose two cameras are at least that far apart (mm)."""
    jobs, rng, K = [], np.random.default_rng(seed), c3vd_K()
    for seq in sequences or [osp.basename(d) for d in c3vd_sequences(root)]:
        poses = c3vd_poses(root, seq)
        for gap in gaps:
            idx = np.arange(5, len(poses) - gap - 5)
            if min_baseline > 0:
                idx = np.array([i for i in idx if np.linalg.norm((np.linalg.inv(poses[i + gap]) @ poses[i])[:3, 3]) >= min_baseline], int)
            if per_gap and len(idx) > per_gap:
                idx = np.sort(rng.choice(idx, per_gap, replace=False))
            for i in idx:
                T = np.linalg.inv(poses[i + gap]) @ poses[i]                                  # camera-to-world: X_1 = C_1^-1 C_0 X_0
                jobs.append((root, seq, int(i), int(i + gap), K, T, f"c3vd/{seq}/{i:04d}-{i + gap:04d}",
                             {"seq": seq, "stride": int(gap), "rot_bin": _rot_bin(_turn(T))}))
    return jobs


def _load_c3vd(job, size):
    root, seq, i, j, K, T, name, tag = job
    return make_pair(c3vd_frame(root, seq, i), c3vd_frame(root, seq, j), size, K, K, T, name=name, tag=tag)


def _load_c3vd_star(job_size):
    job, size = job_size
    return _load_c3vd(job, size)


# ---------------------------------------------------------------------------
# YFCC100M (the "phototourism" test set of the matching literature: buckingham_palace, notre_dame_front_facade,
# reichstag and sacre_coeur, 1000 image pairs each).  The images come from the IMC-2020 PhotoTourism archives
# (www.cs.ubc.ca/research/kmyi_data/imw2020/TrainingData): <scene>/dense/images = the undistorted images,
# <scene>/dense/sparse = the COLMAP model (PINHOLE cameras, world-to-camera poses),
# <scene>/dense/stereo/depth_maps_clean_300_th_0.10 = the MVS depth maps (.h5).  The pairs are the standard list
# (SuperGlue's yfcc_test_pairs_with_gt.txt: <root>/yfcc_test_pairs_with_gt.txt or <root>/../yfcc100m/); K and the poses
# are the scene's own model, so they fit these images (tools/zcode_check_yfcc.py compares them with the list).  None of
# the four scenes is among the two scenes the decoupler's MegaDepth training pairs were made of.
# ---------------------------------------------------------------------------
YFCC_SCENES = ("buckingham_palace", "notre_dame_front_facade", "reichstag", "sacre_coeur")
YFCC_PAIRS_FILE = "yfcc_test_pairs_with_gt.txt"
YFCC_DEPTH_DIR = "depth_maps_clean_300_th_0.10"
COLMAP_CAMERA_MODELS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12, 11: 16, 12: 6}   # model id -> parameter count


def yfcc_pairs_file(root, pairs_file=None):
    """The standard list: the given path, <root>/yfcc_test_pairs_with_gt.txt or <root>/../yfcc100m/yfcc_test_pairs_with_gt.txt."""
    for path in (pairs_file, osp.join(root, YFCC_PAIRS_FILE), osp.join(osp.dirname(root.rstrip("/\\")), "yfcc100m", YFCC_PAIRS_FILE)):
        if path and osp.isfile(path):
            return path
    raise FileNotFoundError(f"no {YFCC_PAIRS_FILE} next to {root} (see YFCC_PAIRS_FILE)")


def yfcc_pairs(path):
    """(scene, image 0, image 1, K0, K1, T_0to1) of the standard list; the calibration is the one of the list's own image copies."""
    out = []
    for line in open(path):
        a = line.split()
        if len(a) != 38:
            continue
        v = np.array([float(x) for x in a[4:]])
        out.append((a[0].split("/")[0], a[0].split("/")[-1], a[1].split("/")[-1], v[:9].reshape(3, 3), v[9:18].reshape(3, 3), v[18:].reshape(4, 4)))
    return out


def colmap_model(folder):
    """COLMAP binary model: cameras {id: (model id, width, height, params)}, images {name: (qvec w x y z, tvec, camera id)}."""
    import struct

    def read(f, fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

    cams, imgs = {}, {}
    with open(osp.join(folder, "cameras.bin"), "rb") as f:
        for _ in range(read(f, "Q")[0]):
            cid, mid, w, h = read(f, "iiQQ")
            cams[cid] = (mid, w, h, read(f, f"{COLMAP_CAMERA_MODELS[mid]}d"))
    with open(osp.join(folder, "images.bin"), "rb") as f:
        for _ in range(read(f, "Q")[0]):
            read(f, "i")                                   # the image id (the name is the key here)
            q, t, cid = read(f, "4d"), read(f, "3d"), read(f, "i")[0]
            name = b""
            while True:                                   # a null-terminated name, then the 2D points (24 bytes each)
                c = f.read(1)
                if c == b"\x00" or not c:
                    break
                name += c
            f.seek(read(f, "Q")[0] * 24, 1)
            imgs[name.decode()] = (q, t, cid)
    return cams, imgs


def yfcc_jobs(root, pairs_file=None, scenes=None):
    """The standard pairs of ``scenes`` whose two images are in the scene's model.  K and world-to-camera poses come from
    the model (the dense images are undistorted PINHOLE images), so T_0to1 = P_1 P_0^-1 as in MegaDepth."""
    scenes = tuple(scenes or YFCC_SCENES)
    listed = yfcc_pairs(yfcc_pairs_file(root, pairs_file))
    jobs = []
    for scene in scenes:
        folder = osp.join(root, scene, "dense")
        if not osp.isfile(osp.join(folder, "sparse", "images.bin")):
            continue
        cams, imgs = colmap_model(osp.join(folder, "sparse"))
        K, P = {}, {}
        for n, (q, t, cid) in imgs.items():
            mid, _, _, par = cams[cid]
            if mid == 1:                                  # PINHOLE
                K[n] = np.array([[par[0], 0.0, par[2]], [0.0, par[1], par[3]], [0.0, 0.0, 1.0]])
            elif mid == 0:                                # SIMPLE_PINHOLE
                K[n] = np.array([[par[0], 0.0, par[1]], [0.0, par[0], par[2]], [0.0, 0.0, 1.0]])
            else:
                raise ValueError(f"{scene}: camera model {mid} is not a pinhole (undistort the images first)")
            P[n] = _quat_to_matrix(t[0], t[1], t[2], q[1], q[2], q[3], q[0])       # COLMAP stores (w, x, y, z)
        k = 0
        for s, a, b, _, _, _ in listed:
            if s == scene and a in imgs and b in imgs:
                jobs.append((scene, a, b, K[a], K[b], P[a], P[b], None, f"yfcc/{scene}/{k}"))
                k += 1
    return jobs


def _load_yfcc(job, root, size):
    scene, name_i, name_j, K0, K1, P0, P1, _, name = job
    base = osp.join(root, scene, "dense")
    image0, image1 = _rgb(osp.join(base, "images", name_i)), _rgb(osp.join(base, "images", name_j))
    import h5py

    def depth(name):
        p = osp.join(base, "stereo", YFCC_DEPTH_DIR, name[:-4] + ".h5")
        if not osp.isfile(p):
            return None
        with h5py.File(p, "r") as h:
            d = np.array(h["depth"], np.float32)
            return np.where(np.array(h["mask"]) > 0, d, 0.0) if "mask" in h else np.where(np.isfinite(d), d, 0.0)

    d0, d1 = depth(name_i), depth(name_j)
    T = P1 @ np.linalg.inv(P0)                            # world-to-camera poses, as in MegaDepth: X_1 = P1 P0^-1 X_0
    return make_pair(image0, image1, size, K0, K1, T, d0, d1, name=name, tag={"scene": scene, "depth": d0 is not None and d1 is not None})


def _load_yfcc_star(job_size_root):
    job, root, size = job_size_root
    return _load_yfcc(job, root, size)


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
    elif benchmark in ("tum", "bonn"):
        # every sequence folder under root (or only those containing one of kw["sequences"]), per_stride pairs
        # per stride (default 50): 150 pairs per sequence and stride set; bonn = the same layout with its own calibration
        jobs = []
        fix = bonn_pose_fix() if benchmark == "bonn" else None
        for seq_dir in sorted(glob.glob(osp.join(root, "*"))):
            if osp.isdir(osp.join(seq_dir, "rgb")) and (not kw.get("sequences") or any(s in osp.basename(seq_dir) for s in kw["sequences"])):
                jobs += tum_jobs(seq_dir, kw.get("strides", (10, 25, 45)), kw.get("per_stride", 50), kw.get("seed", 0), pose_fix=fix)
        args = [(job, size, DEPTH_SCALE[benchmark]) for job in jobs]
        load = _load_tum_star
    elif benchmark == "7scenes":
        jobs = seven_scenes_jobs(root, kw.get("sequences"), kw.get("per_scene") or 100, kw.get("seed", 0))
        args = [(job, size) for job in jobs]
        load = _load_7scenes_star
    elif benchmark == "egodeform":
        jobs = egodeform_jobs(root, kw.get("gaps", (30, 45)), kw.get("per_scene") or 6, kw.get("seed", 0), kw.get("versions"))[::step]
        args = [(job, size) for job in jobs]
        load = _load_egodeform_star
    elif benchmark == "scared":
        args = [(job, size) for job in scared_jobs(root, kw.get("per_scene") or 0, step)]
        load = _load_scared_star
    elif benchmark == "stereomis":
        # every tracking sequence under root (or those containing one of kw["sequences"]); kw["calib_root"] = the full
        # release (StereoCalibration.ini of P1 / P2_k / P3); --strides are frame gaps in tracked frames
        jobs = stereomis_jobs(root, kw.get("calib_root"), kw.get("strides", (10, 25, 45)), kw.get("per_stride", 50), kw.get("seed", 0))
        want = kw.get("sequences") or STEREO_MIS_SEQUENCES
        jobs = [j for j in jobs if any(s in j[5] for s in want)]
        args = [(job, size) for job in jobs[::step]]
        load = _load_stereomis_star
    elif benchmark == "kitti":
        # sequences under root (or only kw["sequences"]); --strides are frame gaps, --per-stride pairs per sequence and gap
        jobs = kitti_jobs(root, kw.get("sequences") or KITTI_SEQUENCES, kw.get("strides", (5, 15)), kw.get("per_stride", 50), seed=kw.get("seed", 0))
        args = [(job, size) for job in jobs[::step]]
        load = _load_kitti_star
    elif benchmark == "sintel":
        # kw["passes"] = clean / final (both by default), kw["gaps"] = frame gaps of the pairs (consecutive frames by default),
        # kw["per_scene"] = pairs per sequence and gap (0 = all), kw["sequences"] = a substring filter
        jobs = sintel_jobs(root, kw.get("passes", SINTEL_PASSES), kw.get("sequences"), kw.get("gaps", (1,)),
                           kw.get("per_scene") or 0, kw.get("seed", 0))
        args = [(job, size) for job in jobs[::step]]
        load = _load_sintel_star
    elif benchmark == "yfcc":
        # kw["sequences"] (or kw["scenes"]) = the scenes to use, default: the four test scenes; kw["pairs_file"] = another list
        jobs = yfcc_jobs(root, kw.get("pairs_file"), kw.get("scenes") or kw.get("sequences") or YFCC_SCENES)
        args = [(job, root, size) for job in jobs[::step]]
        load = _load_yfcc_star
    elif benchmark == "c3vd":
        # kw["sequences"] = a substring filter (default: the seven in-step sequences), --strides are frame gaps, --per-stride
        # pairs per sequence and gap, --min-baseline the smallest camera baseline of a pair (mm)
        seqs = [osp.basename(d) for d in c3vd_sequences(root)]
        seqs = kw.get("sequences") and [s for s in seqs if any(x in s for x in kw["sequences"])] or [s for s in seqs if s in C3VD_SEQUENCES]
        jobs = c3vd_jobs(root, seqs, kw.get("strides", (10, 25, 45)), kw.get("per_stride", 50), kw.get("seed", 0),
                           C3VD_MIN_BASELINE_MM if kw.get("min_baseline") is None else kw["min_baseline"])
        args = [(job, size) for job in jobs[::step]]
        load = _load_c3vd_star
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
