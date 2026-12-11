"""Training data for the ego decoupler: every source yields one item per image pair with everything needed to
build the ground truth on the GPU (``egomatch.losses.make_targets``):

    image0, image1      (3, H, W) float32, ImageNet-normalized RGB on a common canvas (H, W)
    K0, K1              (3, 3)   intrinsics in canvas pixels
    T_0to1              (4, 4)   X_B = T_0to1 @ X_A
    depth0, depth1      (H, W)   any consistent unit, 0 = invalid (holes, padding)
    valid0, valid1      (H, W)   1 where the canvas holds real image content
    static0             (H, W)   in [0, 1]: 0 = independently moving / deforming pixel of image A (default 1)
    flow_obs0           (2, H, W) observed flow of A when the source provides it (else zeros, see ``has_flow``)
    has_flow            ()       1 if ``flow_obs0`` is meaningful (dynamic / non-rigid sources)
    source              ()       integer id of the source

Verified locally on TUM RGB-D and on the endoscopy simulation pairs; the MegaDepth and ScanNet readers follow
the LoFTR / EfficientLoFTR preprocessing layout and have not been run yet (no such data on this machine).
"""
from __future__ import annotations

import glob
import os
import os.path as osp
import pickle
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ..decoupler import normalize_image

SOURCES = {"tum": 0, "bonn": 1, "egodeform": 2, "megadepth": 3, "scannet": 4, "tartanair": 5}


# ---------------------------------------------------------------------------
# Canvas: resize + pad, keeping geometry exact
# ---------------------------------------------------------------------------

def _to_canvas(image, K, depth, out_h, out_w, flow=None, mask=None, interp=cv2.INTER_AREA):
    """Resize (keeping the aspect ratio, longest edge fits) and pad to (out_h, out_w) at the top-left.
    Returns the resized image, resized intrinsics, resized depth, resized flow (or None), resized mask (or None)."""
    h0, w0 = image.shape[:2]
    scale = min(out_h / h0, out_w / w0)
    h1, w1 = max(1, int(round(h0 * scale))), max(1, int(round(w0 * scale)))
    sx, sy = w1 / w0, h1 / h0
    image_r = cv2.resize(image, (w1, h1), interpolation=interp)
    K_r = np.diag([sx, sy, 1.0]) @ K.astype(np.float64)
    # Exact pixel-center mapping u' = s u + (s - 1) / 2 (bilinear resampling convention).
    K_r = np.array([[1.0, 0.0, (sx - 1) / 2], [0.0, 1.0, (sy - 1) / 2], [0.0, 0.0, 1.0]]) @ K_r
    depth_r = cv2.resize(depth.astype(np.float32), (w1, h1), interpolation=cv2.INTER_NEAREST) if depth is not None else None
    flow_r = None
    if flow is not None:
        flow_r = cv2.resize(flow.transpose(1, 2, 0).astype(np.float32), (w1, h1), interpolation=cv2.INTER_LINEAR)
        flow_r = flow_r * np.array([sx, sy], np.float32)
        flow_r = flow_r.transpose(2, 0, 1)
    mask_r = cv2.resize(mask.astype(np.float32), (w1, h1), interpolation=cv2.INTER_NEAREST) if mask is not None else np.ones((h1, w1), np.float32)
    return image_r, K_r, depth_r, flow_r, mask_r


def _pad(array, out_h, out_w, constant=0.0):
    """Pad an (H, W, ...) array at the bottom/right to (out_h, out_w)."""
    array = np.asarray(array)
    assert out_h >= array.shape[0] and out_w >= array.shape[1], (array.shape, out_h, out_w)
    pad = [(0, out_h - array.shape[0]), (0, out_w - array.shape[1])] + [(0, 0)] * (array.ndim - 2)
    return np.pad(array, pad, mode="constant", constant_values=constant)


def build_item(image0, image1, K0, K1, T_0to1, depth0, depth1, out_h, out_w,
               static0=None, flow_obs0=None, source=0, augment=None):
    """Assemble a canvas item from full-resolution inputs (numpy, RGB uint8 images).  The two images may differ in
    size and aspect ratio (MegaDepth photos): each is resized to fit the canvas and both are then padded to their
    common size, where the padding is invalid (valid = 0) and carries no depth."""
    i0, K0r, d0r, f0r, m0r = _to_canvas(image0, K0, depth0, out_h, out_w, flow_obs0)
    i1, K1r, d1r, _, m1r = _to_canvas(image1, K1, depth1, out_h, out_w)
    if static0 is not None:
        s0r = cv2.resize(static0.astype(np.float32), (i0.shape[1], i0.shape[0]), interpolation=cv2.INTER_NEAREST)
    else:
        s0r = np.ones(i0.shape[:2], np.float32)
    h, w = max(i0.shape[0], i1.shape[0]), max(i0.shape[1], i1.shape[1])
    if i0.shape[:2] != (h, w) or i1.shape[:2] != (h, w):
        i0, i1, s0r = _pad(i0, h, w, 0), _pad(i1, h, w, 0), _pad(s0r, h, w, 1.0)
        d0r = None if d0r is None else _pad(d0r, h, w, 0.0)
        d1r = None if d1r is None else _pad(d1r, h, w, 0.0)
        m0r, m1r = _pad(m0r, h, w, 0.0), _pad(m1r, h, w, 0.0)
        if f0r is not None:
            f0r = np.pad(f0r, ((0, 0), (0, h - f0r.shape[1]), (0, w - f0r.shape[2])), mode="constant")
    item = {
        "image0": i0, "image1": i1, "K0": K0r, "K1": K1r, "T_0to1": np.asarray(T_0to1, np.float64),
        "depth0": d0r, "depth1": d1r, "valid0": m0r, "valid1": m1r, "static0": s0r,
        "flow_obs0": f0r if f0r is not None else np.zeros((2,) + i0.shape[:2], np.float32),
        "has_flow": float(f0r is not None), "source": float(source), "canvas": (out_h, out_w),
        "flow_id0": np.zeros((2,) + i0.shape[:2], np.float32),      # filled by the camera view augmentation (augment.py)
    }
    if augment is not None:
        item = augment(item)
    return item


def finalize(item):
    """numpy item -> float tensors of the canvas size (``item["canvas"]``, set by ``build_item``)."""
    out_h, out_w = item["canvas"]
    tensor = {}
    for key in ("image0", "image1"):
        tensor[key] = normalize_image(torch.from_numpy(_pad(item[key], out_h, out_w)).permute(2, 0, 1).float() / 255.0)
    for key in ("depth0", "depth1", "valid0", "valid1", "static0"):
        tensor[key] = torch.from_numpy(_pad(item[key], out_h, out_w)).float()
    tensor["flow_obs0"] = torch.from_numpy(_pad(item["flow_obs0"].transpose(1, 2, 0), out_h, out_w)).permute(2, 0, 1).float()
    tensor["K0"] = torch.from_numpy(np.asarray(item["K0"], np.float32))
    tensor["K1"] = torch.from_numpy(np.asarray(item["K1"], np.float32))
    tensor["T_0to1"] = torch.from_numpy(np.asarray(item["T_0to1"], np.float32))
    tensor["flow_id0"] = torch.from_numpy(_pad(item["flow_id0"].transpose(1, 2, 0), out_h, out_w)).permute(2, 0, 1).float()
    tensor["has_flow"] = torch.tensor(float(item["has_flow"]))
    tensor["source"] = torch.tensor(float(item["source"]))
    return tensor


def collate(items):
    return {key: torch.stack([item[key] for item in items]) for key in items[0]}


# ---------------------------------------------------------------------------
# TUM / Bonn RGB-D layout (rgb/, depth/, rgb.txt, depth.txt, groundtruth.txt)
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


class TUMPairDataset(Dataset):
    """Pairs from a TUM or Bonn RGB-D sequence with a motion-capture trajectory.

    ``gap`` frames are skipped between the two images (sampled uniformly in ``gap_range``); with ``n_per_gap``
    draws per frame the epoch length is deterministic. Dynamic-object masks (``mask/`` PNGs, Bonn) become
    ``static0 = 0``.
    """

    def __init__(self, root, out_hw=(256, 320), gap_range=(5, 60), n_per_frame=1, depth_scale=5000.0,
                 max_time_diff=0.02, source=SOURCES["tum"], augment=None):
        self.root, self.out_h, self.out_w = Path(root), out_hw[0], out_hw[1]
        self.gap_range, self.n_per_frame, self.depth_scale = gap_range, n_per_frame, depth_scale
        self.max_time_diff, self.source, self.augment = max_time_diff, source, augment
        rgb = _read_list(self.root / "rgb.txt")
        depth = _read_list(self.root / "depth.txt")
        gt = _read_list(self.root / "groundtruth.txt")
        depth_ts, gt_ts = np.array([d[0] for d in depth]), np.array([g[0] for g in gt])
        self.frames = []
        for ts, name in rgb:
            di, gi = int(np.argmin(np.abs(depth_ts - ts))), int(np.argmin(np.abs(gt_ts - ts)))
            if abs(depth_ts[di] - ts) > max_time_diff or abs(gt_ts[gi] - ts) > max_time_diff:
                continue
            tx, ty, tz, qx, qy, qz, qw = (float(v) for v in gt[gi][1])
            self.frames.append({"rgb": self.root / name[0], "depth": self.root / depth[di][1][0],
                                "T_cw": _quat_to_matrix(tx, ty, tz, qx, qy, qz, qw)})
        if "bonn" in str(self.root).lower():                       # Bonn: marker-body poses in a buggy frame -> camera poses
            from ..bench.pairs import bonn_pose_fix
            X = bonn_pose_fix()
            for frame in self.frames:
                frame["T_cw"] = X @ frame["T_cw"] @ np.linalg.inv(X)
        self.index = [(i, i + int(g)) for i in range(len(self.frames)) for g in self._gaps(i)]

    def _gaps(self, i):
        lo, hi = self.gap_range
        return [int(g) for g in np.random.default_rng(1000 + i).integers(lo, hi + 1, size=self.n_per_frame)
                if i + int(g) < len(self.frames)]

    def __len__(self):
        return len(self.index)

    def _read(self, frame):
        image = cv2.cvtColor(cv2.imread(str(frame["rgb"])), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(str(frame["depth"]), cv2.IMREAD_UNCHANGED)
        depth = np.zeros(image.shape[:2], np.float32) if depth is None else depth.astype(np.float32) / self.depth_scale
        return image, depth

    def __getitem__(self, idx):
        i, j = self.index[idx]
        image0, depth0 = self._read(self.frames[i])
        image1, depth1 = self._read(self.frames[j])
        T = np.linalg.inv(self.frames[j]["T_cw"]) @ self.frames[i]["T_cw"]
        static0 = None
        mask_dir = self.root / "mask"                       # Bonn: instance masks of the dynamic objects
        if mask_dir.is_dir():
            mask = cv2.imread(str(mask_dir / self.frames[i]["rgb"].name), cv2.IMREAD_GRAYSCALE)
            static0 = np.ones(image0.shape[:2], np.float32) if mask is None else (mask == 0).astype(np.float32)
        K = self.intrinsics()
        return finalize(build_item(image0, image1, K, K, T, depth0, depth1, self.out_h, self.out_w,
                                   static0=static0, source=self.source, augment=self.augment))

    def intrinsics(self):
        """``intrinsics.txt`` of the sequence, else the official TUM RGB-D calibration of the Freiburg 1 / 2 / 3 rigs
        or the calibration published for the Bonn RGB-D Dynamic dataset (its archive ships no intrinsics file)."""
        calib = self.root / "intrinsics.txt"
        if calib.is_file():
            return np.loadtxt(calib).reshape(3, 3)
        name = str(self.root).lower()
        if "bonn" in name:
            return np.array([[542.822841, 0.0, 315.593520], [0.0, 542.576870, 237.756098], [0.0, 0.0, 1.0]])
        if "freiburg1" in name:
            return np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]])
        if "freiburg2" in name:
            return np.array([[520.9, 0.0, 325.1], [0.0, 521.0, 249.7], [0.0, 0.0, 1.0]])
        if "freiburg3" in name:
            return np.array([[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0]])
        raise FileNotFoundError(f"{calib} not found: provide the intrinsics of {self.root}")


def _quat_to_matrix(tx, ty, tz, qx, qy, qz, qw):
    """(w, x, y, z) quaternion -> camera-to-world matrix."""
    norm = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    R = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [tx, ty, tz]
    return T


# ---------------------------------------------------------------------------
# Endoscopy simulation pairs (EgoDeform, the user's own data with exact GT)
# ---------------------------------------------------------------------------

# Scenes of EgoDeform that no training run sees (20 of the 191; whole groups, so that no sibling of a held-out motion
# pattern is trained on): four camera patterns, the four imaging conditions, two temporal patterns, two camera / tissue
# couplings, four deformations at their largest amplitude, two static fractions, one compound and one tissue-only
# motion.  ``build_datasets`` drops them for ``egodeform:<root>:exclude=holdout`` and the benchmark "egodeform" of
# egomatch/bench/pairs.py evaluates on exactly these.
EGODEFORM_HOLDOUT = (
    "camera_03_roll_constant", "camera_04_orbit_smooth_point_to_point", "camera_07_forward_backward_periodic",
    "camera_09_rcm_tremor",
    "imaging_high_frequency_texture", "imaging_low_light", "imaging_noise", "imaging_specular",
    "temporal_drift", "temporal_impulse",
    "related_R1_camera_driven_by_tissue", "ambiguity_S3_pure_rotation_deformation",
    "core_centerline_shift_mixed_8.0mm", "core_torsion_mixed_8.0mm", "core_local_push_optical_4.0mm",
    "core_peristalsis_lateral_2.0mm",
    "static_fraction_0.00", "static_fraction_0.50",
    "multi_torsion_local_push", "tissue_respiration",
)


class EgoDeformPairDataset(Dataset):
    """Stride-16 pairs of ``training_pairs/expanded_v2_stride16/<scene>/<version>/*.npz``. They carry the exact
    observed / camera / tissue flows, so the residual (tissue) motion is supervised directly. The camera motion
    per step is tiny: use ``augment=roll_camera`` to create wide-baseline rotations with exact ground truth."""

    def __init__(self, root, out_hw=(256, 320), scenes=None, versions=("camera_only", "tissue_only", "both"),
                 augment=None, source=SOURCES["egodeform"]):
        self.root, self.out_h, self.out_w = Path(root), out_hw[0], out_hw[1]
        self.augment, self.source = augment, source
        self.files = []
        for scene in (sorted(os.listdir(self.root)) if scenes is None else scenes):
            for version in versions:
                folder = self.root / scene / version
                if folder.is_dir():
                    self.files.extend(sorted(folder.glob("*.npz")))
        if not self.files:
            raise FileNotFoundError(f"no pairs under {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with np.load(self.files[idx]) as d:
            image0 = d["image_k"][..., ::-1].copy()                       # BGR -> RGB
            image1 = d["image_next"][..., ::-1].copy()
            K = d["intrinsic"].astype(np.float64)
            T = d["T_relative"].astype(np.float64)
            depth0 = d["depth_mm"].astype(np.float32)
            # No depth for the second frame: this source ships its own visibility and flows, so the depth
            # consistency test is skipped (``has_flow`` tells make_targets so).
            depth1 = np.zeros_like(depth0)
            valid0 = d["visible"].astype(np.float32)
            static0 = d["static_anchor"].astype(np.float32) if "static_anchor" in d.files else None
            flow_obs0 = d["observed_flow_gt"].astype(np.float32).transpose(2, 0, 1)
        item = build_item(image0, image1, K, K, T, depth0, depth1, self.out_h, self.out_w,
                          static0=static0, flow_obs0=flow_obs0, source=self.source, augment=None)
        # This source ships its own visibility: onto the canvas first, so that the canvas fits it, and BEFORE the camera
        # view augmentation, which then warps it together with the image and the flow.  (Before 2026-12-05 23:30 the mask
        # of the npz size -- a quarter of the canvas, in its top-left corner -- was written over the finished item: it
        # covered a quarter of the image without an augmentation, and under a roll or a shift it no longer lay on the
        # content, so black borders carried a zero flow as "valid".)
        item["valid0"] = item["valid0"] * cv2.resize(valid0, (item["image0"].shape[1], item["image0"].shape[0]),
                                                     interpolation=cv2.INTER_NEAREST)
        if self.augment is not None:
            item = self.augment(item)
        return finalize(item)


# ---------------------------------------------------------------------------
# MegaDepth (LoFTR preprocessing) and ScanNet (raw scans + LoFTR pair indices)
# ---------------------------------------------------------------------------

def _read_rgb(path):
    """RGB uint8 image; a missing or unreadable file raises with its path instead of an opaque OpenCV assertion."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _read_depth(path):
    if not osp.isfile(str(path)):
        raise FileNotFoundError(f"missing depth file {path}")
    if str(path).endswith((".h5", ".hdf5")):
        import h5py
        with h5py.File(path, "r") as f:
            return np.array(f["depth"]).astype(np.float32)
    data = np.load(path, allow_pickle=True)
    return (data["arr_0"] if hasattr(data, "files") else np.asarray(data)).astype(np.float32)


def _load_index(path):
    """Scene index of MegaDepth / ScanNet: an ``.npz`` (zip container) or, despite the extension, a pickled dict --
    the LoFTR ScanNet indices and the DKM / RoMa MegaDepth-1500 indices are pickles."""
    with open(path, "rb") as f:
        head = f.read(2)
    if head == b"PK":
        with np.load(path, allow_pickle=True) as data:
            return {key: data[key] for key in data.files}
    with open(path, "rb") as f:
        return pickle.load(f)


class MegaDepthPairDataset(Dataset):
    """MegaDepth with LoFTR-style scene indices: ``<index_dir>/<scene>.npz`` holds ``image_paths``, ``depth_paths``,
    ``intrinsics`` (N, 3, 3), ``poses`` (N, 4, 4, world-to-camera) and ``pair_infos`` = [[idx0, idx1], overlap,
    central_matches]; ``T_0to1 = T1 @ inv(T0)`` as in LoFTR.  The file is an ``.npz`` of the LoFTR preprocessing (paths
    relative to ``root``) or a pickled dict of the DKM / RoMa MegaDepth-1500 release (paths of the authors' server,
    most entries ``None``).  A path is resolved as ``root/<stored path>`` if that exists, otherwise as the DKM layout
    ``root/<scene>/images/<name>`` and ``root/<scene>/depths/<name>``.  ``scene_ids=None`` uses every ``*.npz`` of the
    index directory.  Run ``tools/audit_data.py`` on a new layout before training on it."""

    def __init__(self, root, index_dir, scene_ids=None, out_hw=(384, 512), min_overlap=0.3, augment=None, source=SOURCES["megadepth"]):
        self.root, self.out_h, self.out_w = Path(root), out_hw[0], out_hw[1]
        self.augment, self.source = augment, source
        index_dir = Path(index_dir)
        if scene_ids is None:
            scene_ids = sorted(p.stem for p in index_dir.glob("*.npz"))
        self.scenes, self.pairs = {}, []
        for scene in scene_ids:
            info = _load_index(index_dir / f"{scene}.npz")
            self.scenes[scene] = {k: list(info[k]) for k in ("image_paths", "depth_paths", "intrinsics", "poses")}
            n = len(self.scenes[scene]["image_paths"])
            for idx, (pair, overlap, _) in enumerate(info["pair_infos"]):
                if overlap >= min_overlap:                              # test indices wrap around the image list
                    self.pairs.append((scene, idx, int(pair[0]) % n, int(pair[1]) % n))
        if not self.pairs:
            raise FileNotFoundError(f"no pair above overlap {min_overlap} in {index_dir} for {list(scene_ids)[:5]}")

    def __len__(self):
        return len(self.pairs)

    def _file(self, scene, kind, index):
        """Path of image ``index`` (``kind='image'``) or its depth (``'depth'``) of ``scene``."""
        info = self.scenes[scene]
        image = info["image_paths"][index]
        if not isinstance(image, str):
            raise FileNotFoundError(f"scene {scene}: image {index} has no path in the index")
        stored = info["depth_paths"][index] if kind == "depth" else image
        if isinstance(stored, str) and (self.root / stored).is_file():      # LoFTR layout: relative to the root
            return self.root / stored
        stem = Path(image).stem                                          # DKM layout: <image stem>.h5 for the depth
        folder = self.root / scene.split("_")[0]                          # '0015_0.1_0.3.npz' -> scene folder '0015'
        return folder / "depths" / f"{stem}.h5" if kind == "depth" else folder / "images" / Path(image).name

    def __getitem__(self, idx):
        scene, _, i, j = self.pairs[idx]
        info = self.scenes[scene]
        read = lambda n: _read_rgb(self._file(scene, "image", n))
        image0, image1 = read(i), read(j)
        depth0 = _read_depth(str(self._file(scene, "depth", i)))
        depth1 = _read_depth(str(self._file(scene, "depth", j)))
        T0, T1 = np.asarray(info["poses"][i], np.float64), np.asarray(info["poses"][j], np.float64)
        return finalize(build_item(image0, image1, np.asarray(info["intrinsics"][i], np.float64),
                                   np.asarray(info["intrinsics"][j], np.float64), T1 @ np.linalg.inv(T0),
                                   depth0, depth1, self.out_h, self.out_w, source=self.source, augment=self.augment))


class ScanNetPairDataset(Dataset):
    """Raw scans ``root/sceneXXXX_XX/{color,depth,pose,intrinsic}`` with LoFTR pair indices
    (``index_dir/<scene>.npz`` holding ``name`` = [scene, sub, stem0, stem1] and, for training, ``score``; the
    RoMa ScanNet-1500 release adds ``rel_pose`` = 3x4, kept as ``self.rel_poses`` for the data audit) and an
    intrinsics file ``intrinsic/intrinsic_color.txt`` per scene. Poses are camera-to-world in ScanNet, hence
    ``T_0to1 = inv(T1) @ T0``."""

    def __init__(self, root, index_dir, scene_ids=None, out_hw=(384, 512), min_overlap=0.3, augment=None, source=SOURCES["scannet"]):
        self.root, self.out_h, self.out_w = Path(root), out_hw[0], out_hw[1]
        self.augment, self.source = augment, source
        self.pairs, self.rel_poses = [], []
        for file in sorted(Path(index_dir).glob("*.npz")):
            if scene_ids is not None and file.stem not in scene_ids:
                continue
            data = _load_index(file)
            names, rel = data["name"], data.get("rel_pose")
            if "score" in data:
                keep = data["score"] > min_overlap
                names = names[keep]
                rel = None if rel is None else rel[keep]
            for k, row in enumerate(names):
                self.pairs.append(tuple(int(v) for v in row))
                self.rel_poses.append(None if rel is None else np.asarray(rel[k], np.float64).reshape(3, 4))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        scene, sub, stem0, stem1 = self.pairs[idx]
        name = f"scene{scene:04d}_{sub:02d}"
        folder = self.root / name
        image0 = _read_rgb(folder / "color" / f"{stem0}.jpg")
        image1 = _read_rgb(folder / "color" / f"{stem1}.jpg")
        for stem in (stem0, stem1):
            for kind in ("depth", "pose"):
                if not (folder / kind / f"{stem}.{'png' if kind == 'depth' else 'txt'}").is_file():
                    raise FileNotFoundError(f"missing {kind} of {name} frame {stem}: {folder / kind}")
        depth0 = cv2.imread(str(folder / "depth" / f"{stem0}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        depth1 = cv2.imread(str(folder / "depth" / f"{stem1}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        pose0, pose1 = (np.loadtxt(folder / "pose" / f"{s}.txt").reshape(4, 4) for s in (stem0, stem1))
        K = np.loadtxt(folder / "intrinsic" / "intrinsic_color.txt")[:3, :3]     # ScanNet ships a 4x4 matrix
        return finalize(build_item(image0, image1, K, K, np.linalg.inv(pose1) @ pose0, depth0, depth1,
                                   self.out_h, self.out_w, source=self.source, augment=self.augment))


# ---------------------------------------------------------------------------
# Mixing sources
# ---------------------------------------------------------------------------

class MixedPairs(Dataset):
    """Concatenation of sources with a per-source sampling weight."""

    def __init__(self, datasets, weights=None):
        self.datasets = datasets
        self.weights = list(weights) if weights is not None else [1.0] * len(datasets)
        self.offsets = np.cumsum([0] + [len(d) for d in datasets])

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, idx):
        s = int(np.searchsorted(self.offsets[1:], idx, side="right"))
        return self.datasets[s][idx - int(self.offsets[s])]

    def sampler(self):
        probs = np.concatenate([np.full(len(d), w / len(d)) for d, w in zip(self.datasets, self.weights)])
        probs = probs / probs.sum()
        return WeightedRandomSampler(torch.from_numpy(probs), num_samples=len(probs), replacement=True)

    def interleave(self):
        """Index order that walks the sources round robin (source 0 first): a prefix of the sequence holds pairs of every
        source.  The validation takes the first ``val_batches`` batches, so without it only the first source is validated."""
        order = []
        for k in range(max((len(d) for d in self.datasets), default=0)):
            order += [int(offset + k) for offset, d in zip(self.offsets, self.datasets) if k < len(d)]
        return order


def parse_spec(spec):
    """``"name:root[:key=value ...]"`` -> ``(name, root, options)``.  The known source name takes the first colon
    (the root may be an absolute POSIX path, ``/data/x``); in the rest ``:`` separates the fields except the one of
    a Windows drive (``J:/...``)."""
    head = next((n for n in SOURCES if spec.startswith(n + ":")), None)
    if head is None:
        raise ValueError(f"unknown data source in {spec!r} (expected one of {sorted(SOURCES)}:<root>[:...])")
    parts = [head] + re.split(r"(?<![:/\\]):(?![/\\])", spec[len(head) + 1:])
    return parts[0], parts[1], dict(p.split("=", 1) for p in parts[2:])


def build_datasets(specs, out_hw, augment=None):
    """``specs`` = list of "name:/path[:key=value ...]" strings, e.g.
    ``tum:/data/tum/freiburg1_desk:gap=5,60``, ``megadepth:/data/md:index=/data/md/indices:scenes=0000,0015:min_overlap=0.3``
    (``scenes`` defaults to every ``*.npz`` of the index directory) or ``scannet:/data/scannet:indices=/data/scannet/indices``.
    ``min_overlap`` applies to megadepth and scannet (default 0.3).  Run ``tools/audit_data.py`` on a new machine first."""
    datasets = []
    for spec in specs:
        name, root, opts = parse_spec(spec)
        overlap = float(opts.get("min_overlap", 0.3))
        scenes = opts["scenes"].split(",") if "scenes" in opts else None
        if name in ("tum", "bonn"):
            gap = tuple(int(v) for v in opts.get("gap", "5,60").split(","))
            datasets.append(TUMPairDataset(root, out_hw, gap_range=gap, source=SOURCES[name], augment=augment))
        elif name == "egodeform":
            exclude = set(opts["exclude"].split(",")) if "exclude" in opts else set()
            exclude |= set(EGODEFORM_HOLDOUT) if "holdout" in exclude else set()
            kept = [s for s in sorted(os.listdir(root)) if osp.isdir(osp.join(root, s)) and s not in exclude]
            datasets.append(EgoDeformPairDataset(root, out_hw, scenes=kept, augment=augment))
        elif name == "megadepth":
            datasets.append(MegaDepthPairDataset(root, opts["index"], scenes, out_hw, min_overlap=overlap, augment=augment))
        elif name == "scannet":
            datasets.append(ScanNetPairDataset(root, opts["index"], scenes, out_hw, min_overlap=overlap, augment=augment))
        else:
            raise ValueError(f"unknown data source {name}")
    return datasets
