"""Ego-motion estimates of an external model in the form the ``*_model`` arms take from EpiHDec.

``tools/external_match.py --geometry`` stores, per exported pair, ``geometry/<method>/<roll>/<index>.npz`` with the
relative pose the model predicts (``R`` (3, 3) and ``t`` (3,): X_cam1 = R X_cam0 + t, in the unit of its depth), the
depth of image 0 (``depth`` (H, W)) and its confidence (``conf`` (H, W)), and the intrinsics the model aligned its
geometry with when it estimates them itself (``K0``, ``K1`` (3, 3); a geometry foundation model does).  ``PriorFileRunner.run``
turns them into the dict of ``EpiHDecRunner.run``: the in-plane roll, the rigid ego-flow of every pixel of image 0 (depth
and pose of the model; its own intrinsics, else those of the benchmark, which EpiHDec gets), the ``EgoPrior`` of the
attention-bias arms (an isotropic tolerance of ``sigma_px``, the fundamental matrix of the pose, a gate from the fraction
of confident depth) and the decoupler metrics.  Pixels below dust3r's demo threshold (``DEMO_CONF``, 3 for MASt3R and
DUNE-MASt3R) are left out of the flow mask; VGGT's depth confidence gets no mask: 59\% of the pixels of a ScanNet pair
sit at its floor (1.0), so it separates nothing.  So de-roll, image warp and attention bias run with the prior of a
geometry foundation model (MASt3R, DUNE-MASt3R, VGGT) on the pairs EpiHDec's prior is evaluated on:

    python tools/run_bench.py --bench scannet1500 --step 6 --methods sift sp_lg eloftr \
        --arms raw warp_gt deroll_oracle bias_gt deroll_model warp_model bias_model --prior <export dir>:mast3r
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .. import geometry as G
from ..conditioning import EgoPrior
from .pairs import Pair


DEMO_CONF = {"mast3r": 3.0, "dune_mast3r": 3.0}                  # absolute confidence thresholds of dust3r's demos


class PriorFileRunner:
    """``run(pair, roll)`` returns what ``EpiHDecRunner.run`` returns for a decoupler that is an external model."""

    def __init__(self, dump, method, device="cpu", sigma_px=3.0, conf_threshold=None):
        self.dump, self.method, self.label = Path(dump), method, f"{method}_prior"
        self.device, self.sigma_px = torch.device(device), float(sigma_px)
        self.conf_threshold = float(conf_threshold) if conf_threshold is not None else DEMO_CONF.get(method, -float("inf"))
        self.files = {}
        for line in open(self.dump / "pairs.jsonl"):
            r = json.loads(line)
            self.files[(float(r["roll"]), r["name"])] = self.dump / "geometry" / method / f"{float(r['roll']):g}" / f"{r['index']}.npz"
        if not self.files:
            raise ValueError(f"no pairs in {self.dump / 'pairs.jsonl'}")
        self.missing = set()

    @staticmethod
    def from_spec(spec, device="cpu"):
        """``<export dir>:<method>`` as ``tools/run_bench.py --prior`` takes it (a drive letter of Windows is kept)."""
        head, method = spec.rsplit(":", 1)
        if "/" in method or not head:
            raise ValueError(f"--prior wants <export dir>:<method>, got {spec!r}")
        return PriorFileRunner(head, method, device=device)

    def run(self, pair: Pair, roll=0.0) -> dict:
        key = (float(roll or 0.0), pair.name)
        if key not in self.files:
            raise KeyError(f"no {self.method} geometry for pair {pair.name!r} (roll {roll:g})")
        g = np.load(self.files[key])
        dev = self.device
        start = time.perf_counter()
        R = torch.from_numpy(g["R"].astype(np.float32))[None].to(dev)
        t = torch.from_numpy(g["t"].astype(np.float32))[None].to(dev)
        h, w = pair.image0.shape[:2]
        depth = torch.from_numpy(g["depth"].astype(np.float32))[None].to(dev)                    # (1, H', W')
        conf = torch.from_numpy(g["conf"].astype(np.float32))[None].to(dev)
        if depth.shape[-2:] != (h, w):
            depth = F.interpolate(depth[None], size=(h, w), mode="nearest")[0]
            conf = F.interpolate(conf[None], size=(h, w), mode="nearest")[0]
        if "K0" in g:                                                         # the intrinsics the model aligned its geometry with
            K0 = torch.from_numpy(np.asarray(g["K0"], np.float32))[None].to(dev)
            K1 = torch.from_numpy(np.asarray(g["K1"], np.float32))[None].to(dev)
        else:
            K0 = torch.from_numpy(np.asarray(pair.K0, np.float32))[None].to(dev)
            K1 = torch.from_numpy(np.asarray(pair.K1, np.float32))[None].to(dev)
        flow, _, _ = G.flow_from_pose_depth(depth, R, t, K0, K1)                                  # (1, 2, H, W)
        roll_hat = float(G.roll_deg_of_rotation(R, K0, h, w)[0])
        good = (depth > 0) & torch.isfinite(flow).all(1) & (conf > self.conf_threshold)
        log_var = torch.log(torch.full_like(depth, self.sigma_px ** 2))[:, None]                   # (1, 1, H, W): sampled per keypoint
        u = F.normalize(t, dim=-1, eps=1e-6)
        Fmat = G.fundamental_from_E(G.essential_from_Ru(R, u), K0, K1)
        gate = good.float().mean()[None]
        prior = EgoPrior(flow, log_var, gate, (h, w), min_sigma=2.0, Fmat=Fmat)
        out = {"prior": prior, "roll": roll_hat, "roll_conf": float("nan"), "gate": float(gate[0]),
               "rotation": R[0].cpu().numpy(), "translation": t[0].cpu().numpy(),
               "flow": flow[0].permute(1, 2, 0).cpu().numpy(), "valid": good[0].cpu().numpy(),       # (H, W, 2), (H, W)
               "dec_ms": 1000.0 * (time.perf_counter() - start)}
        if pair.T_0to1 is not None:                                                     # the definitions of train.validate()
            R_gt = torch.from_numpy(np.asarray(pair.T_0to1[:3, :3], np.float32))[None].to(dev)
            u_gt = torch.from_numpy(np.asarray(pair.T_0to1[:3, 3], np.float32))[None].to(dev)
            out["dec_rot_err"] = float(G.rotation_error_deg(R_gt, R)[0])
            enough = float(u_gt.norm()) > 0.02
            out["dec_dir_err"] = float(torch.rad2deg(torch.acos(torch.clamp(F.cosine_similarity(t, u_gt, dim=1), -1.0, 1.0)))[0]) if enough else float("nan")
            roll_gt = G.roll_deg_of_rotation(R_gt, K0, h, w)
            out["dec_roll_err"] = float(((torch.tensor([roll_hat], device=dev) - roll_gt + 180.0) % 360.0 - 180.0).abs()[0])
            if pair.depth0 is not None:
                from .metrics import gt_correspondence
                uv1, reliable = gt_correspondence(pair.depth0, pair.K0, pair.K1, pair.T_0to1, pair.depth1)
                gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
                gt_flow = np.stack([(uv1[..., 0] - gx)[reliable], (uv1[..., 1] - gy)[reliable]], -1)
                pred = out["flow"][reliable]
                out["dec_epe"] = float(np.linalg.norm(pred - gt_flow, axis=1).mean()) if len(gt_flow) else float("nan")
        return out
