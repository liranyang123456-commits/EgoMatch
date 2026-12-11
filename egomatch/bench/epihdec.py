"""EpiHDec inside the benchmark: run a trained decoupler on a ``Pair`` and turn its outputs into the priors that the
arms use (roll estimate, ego-flow prior for attention biases and RGB warps) and into decoupler metrics.

The pair is put on the training canvas (default 512x640, aspect kept, top-left, padded -- the geometry of the data
pipeline of the training), so the model sees what it was trained on; every output is mapped back to the pixels of the
pair as given.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ..conditioning import EgoPrior  # noqa: E402
from ..decoupler import IMAGENET_MEAN, IMAGENET_STD, EpiHDec  # noqa: E402
from .pairs import Pair  # noqa: E402

cv2.setNumThreads(1)
DEC_KEYS = ("dec_rot_err", "dec_dir_err", "dec_roll_err", "dec_epe", "dec_gate", "dec_roll_conf", "dec_ms")


def _to_canvas(image, K, out_h, out_w):
    """Aspect-keeping resize into the top-left corner of an (out_h, out_w) canvas; returns image, canvas
    intrinsics, content size and the 3x3 map T with p_canvas = T @ p_pair (pixel centres).  Homography-only
    pairs carry no intrinsics: the principal point is then assumed at the centre, as ``arms.roll_pair`` does."""
    h0, w0 = image.shape[:2]
    if K is None:
        fx = fy = float(max(h0, w0))
        K = np.array([[fx, 0.0, (w0 - 1) / 2], [0.0, fy, (h0 - 1) / 2], [0.0, 0.0, 1.0]])
    scale = min(out_h / h0, out_w / w0)
    h1, w1 = max(1, int(round(h0 * scale))), max(1, int(round(w0 * scale)))
    sx, sy = w1 / w0, h1 / h0
    image_c = np.zeros((out_h, out_w, 3), np.uint8)
    image_c[:h1, :w1] = cv2.resize(image, (w1, h1), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    T = np.array([[sx, 0.0, (sx - 1) / 2], [0.0, sy, (sy - 1) / 2], [0.0, 0.0, 1.0]])
    return image_c, T @ np.asarray(K, np.float64), (h1, w1), T


def _pull(map_c, T, hw, device):
    """Sample a (1, C, Hc, Wc) canvas map at the canvas coordinates of the pixels of the pair image ``hw`` = (H, W)."""
    h, w = hw
    gy, gx = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32), torch.arange(w, device=device, dtype=torch.float32),
                            indexing="ij")
    xc, yc = T[0, 0] * gx + T[0, 2], T[1, 1] * gy + T[1, 2]
    hc, wc = map_c.shape[-2:]
    grid = torch.stack([2.0 * xc / wc - 1.0, 2.0 * yc / hc - 1.0], -1)[None]                 # align_corners = False
    return F.grid_sample(map_c.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)[0]


class EpiHDecRunner:
    """A trained EpiHDec; ``run(pair, roll)`` returns a dict with its metrics and its ``EgoPrior`` in the pixels of
    ``pair`` (the same contract as egomatch.bench.prior_file.PriorFileRunner, the ego-motion estimates of another model)."""

    label = "epihdec"                                                                  # method name of its own records

    def __init__(self, ckpt, device="cuda", size=(512, 640), amp="bf16"):
        self.device, self.size = torch.device(device), tuple(size)
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[amp]
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        train_args = state["args"]
        # Checkpoints saved before the matcher flags existed were trained with every flag off.
        self.model = EpiHDec(train_args["arch"], coarse_layers=train_args["coarse_layers"], num_ray_bins=train_args.get("ray_bins", 16),
                             pretrained=False, unfreeze_dino_blocks=train_args["unfreeze_dino_blocks"],
                             flow_mode=train_args.get("flow_mode", "soft"), learn_scale=train_args.get("learn_scale", False),
                             sweep_detach=train_args.get("sweep_detach", "none"),
                             readout=train_args.get("readout", "cross"), token_detach=train_args.get("token_detach", False)).to(self.device)   # checkpoints before 2026-12-05 21:10: cross
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.step = int(state["step"])
        self.ckpt = str(ckpt)

    @torch.no_grad()
    def run(self, pair: Pair, roll: float = 0.0) -> dict:
        from .. import geometry as G
        out_h, out_w = self.size
        i0, K0c, (h0, w0), T0 = _to_canvas(pair.image0, pair.K0, out_h, out_w)
        i1, K1c, (h1, w1), T1 = _to_canvas(pair.image1, pair.K1, out_h, out_w)
        assert np.allclose(T0, T1, atol=1e-6), "the two images must share the working size of the benchmark"

        def tensor(img, h, w):
            x = torch.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
            x = (x - x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
            valid = torch.zeros((1, 1, out_h, out_w), device=self.device)
            valid[:, :, :h, :w] = 1.0
            return x, valid
        x0, v0 = tensor(i0, h0, w0)
        x1, v1 = tensor(i1, h1, w1)
        if self.device != torch.device("cpu"):
            torch.cuda.synchronize(self.device)
        import time
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype is not None and self.device != torch.device("cpu")):
            o = self.model(x0, x1, torch.from_numpy(K0c).float()[None].to(self.device),                 # (1, 3, 3) as in training
                           K_target=torch.from_numpy(K1c).float()[None].to(self.device), valid_a=v0, valid_b=v1)
        if self.device != torch.device("cpu"):
            torch.cuda.synchronize(self.device)
        ms = 1000.0 * (time.perf_counter() - start)
        roll, roll_conf = self.model.roll(o)
        gate = self.model.gate(o)
        h, w = pair.image0.shape[:2]
        T = torch.from_numpy(T0).float().to(self.device)
        pull = lambda m: _pull(m, T, (h, w), self.device)[None]  # noqa: E731
        flow = pull(o["flow_ego"].float())
        flow = flow * flow.new_tensor([1.0 / T[0, 0], 1.0 / T[1, 1]]).view(1, 2, 1, 1)      # canvas pixels -> pair pixels
        Fw = T.T @ o["F"].float() @ T                                                  # p_c = T p_w  =>  F_w = T^T F_c T
        static = o["static"].float().sigmoid()
        prior = EgoPrior(flow, pull(o["log_variance"].float()), gate, (h, w), min_sigma=2.0, Fmat=Fw,
                         log_var_perp=pull(o["log_var_perp"].float()), log_var_para=pull(o["log_var_para"].float()),
                         static_prob=pull(static))
        out = {"prior": prior, "roll": float(roll[0]), "roll_conf": float(roll_conf[0]), "gate": float(gate[0]),
               "rotation": o["rotation"][0].float().cpu().numpy(), "translation": o["translation"][0].float().cpu().numpy(),
               "flow": flow[0].permute(1, 2, 0).cpu().numpy(), "dec_ms": ms}                 # (H, W, 2) as every flow of the bench
        if pair.T_0to1 is not None:                                                     # the definitions of train.validate()
            dev = self.device
            R_gt = torch.from_numpy(np.asarray(pair.T_0to1[:3, :3], np.float32))[None].to(dev)
            u_gt = torch.from_numpy(np.asarray(pair.T_0to1[:3, 3], np.float32))[None].to(dev)
            out["dec_rot_err"] = float(G.rotation_error_deg(R_gt, o["rotation"].float())[0])
            enough = float(u_gt.norm()) > 0.02
            out["dec_dir_err"] = float(torch.rad2deg(torch.acos(torch.clamp(F.cosine_similarity(o["translation"].float(), u_gt, dim=1), -1.0, 1.0)))[0]) if enough else float("nan")
            roll_gt = G.roll_deg_of_rotation(R_gt, torch.from_numpy(np.asarray(pair.K0, np.float32))[None].to(dev), h, w)
            out["dec_roll_err"] = float(((roll.float() - roll_gt + 180.0) % 360.0 - 180.0).abs()[0])
            if pair.depth0 is not None:
                from .metrics import gt_correspondence
                uv1, reliable = gt_correspondence(pair.depth0, pair.K0, pair.K1, pair.T_0to1, pair.depth1)
                gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
                gt_flow = np.stack([(uv1[..., 0] - gx)[reliable], (uv1[..., 1] - gy)[reliable]], -1)
                pred = flow[0].cpu().numpy()[:, reliable].T
                out["dec_epe"] = float(np.linalg.norm(pred - gt_flow, axis=1).mean()) if len(gt_flow) else float("nan")
        return out
