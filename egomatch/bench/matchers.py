"""Feature extraction and matching baselines behind one interface, for the EgoMatch benchmark runs.

Roots come from the environment so that the same code runs on the desktop and on the cloud:
    EGOMATCH_REPOS     directory holding the repositories (LightGlue, accelerated_features, EfficientLoFTR, UFM, RoMa)
    EGOMATCH_WEIGHTS   directory holding the pretrained weights (cloud/02_weights.sh, cloud/jobs/003_weights_extra.job)

SuperPoint / DISK / ALIKED + LightGlue are the released models of the LightGlue paper (sub-pixel keypoints), RoMa
is run at its own working resolution (the protocol of its evaluation) and its matches are mapped back.
"""
from __future__ import annotations

import os
import sys
import time
from copy import deepcopy

import cv2
import numpy as np
import torch
import torch.nn.functional as F

cv2.setNumThreads(1)

REPO_ROOT = os.environ.get("EGOMATCH_REPOS", "J:/ego_feature_matching/repos")
WEIGHT_ROOT = os.environ.get("EGOMATCH_WEIGHTS", "J:/ego_feature_matching/weights")
for _repo in ("accelerated_features", "EfficientLoFTR", "RoMa", "UFM"):
    _p = os.path.join(REPO_ROOT, _repo)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

SPARSE = ("sift", "xfeat", "xfeat_star", "sp_lg", "disk_lg", "aliked_lg")
# Fine-tuned copies of EfficientLoFTR (tools/zcode_finetune_eloftr.py): the control "a matcher that has LEARNT a rolled second
# image".  The path of the checkpoint is the environment variable named here, so that one code path evaluates every copy.
ELOFTR_FINETUNED = {"eloftr_rollft": "EGOMATCH_ELOFTR_ROLLFT", "eloftr_ft": "EGOMATCH_ELOFTR_FT"}
DENSE = ("eloftr", "ufm", "roma") + tuple(ELOFTR_FINETUNED)
ALL = SPARSE + DENSE
# XFeat keeps the keypoint budgets of its reference implementation (its MegaDepth / ScanNet scripts run the light variant
# with the default of 4096 and XFeat* with 10 000) instead of the bench's top_k of the other sparse baselines: with 2048
# the pose AUC@5 on MegaDepth was 6 (XFeat) and 9 (XFeat*) points lower on a 40-pair check; HPatches did not change.
XFEAT_KEYPOINTS = {"xfeat": int(os.environ.get("EGOMATCH_XFEAT_KEYPOINTS", 4096)),
                   "xfeat_star": int(os.environ.get("EGOMATCH_XFEAT_STAR_KEYPOINTS", 10000))}
LIGHTGLUE_FEATURES = {"sp_lg": "superpoint", "disk_lg": "disk", "aliked_lg": "aliked"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# RoMa v1 protocol: coarse resolution and upsampled prediction size of the released checkpoints.
ROMA_SETTINGS = {"outdoor": dict(res=(560, 700), upsample=(840, 1100)), "indoor": dict(res=(560, 560), upsample=(840, 840))}


def to_torch_rgb(img, device, size=None, normalize=False):
    t = torch.from_numpy(np.ascontiguousarray(img)).to(device).permute(2, 0, 1)[None].float() / 255.0
    if size is not None and tuple(t.shape[-2:]) != tuple(size):
        t = F.interpolate(t, size=tuple(size), mode="bilinear", align_corners=False)
    if normalize:
        t = (t - t.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / t.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return t


def gray_tensor(img, device):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return torch.from_numpy(g)[None, None].float().to(device) / 255.0


def _pad32(t):
    """Edge-replicated padding of a (1, 1, H, W) image at the right and bottom to a multiple of 32 (no artificial edge)."""
    h, w = t.shape[2:]
    return F.pad(t, (0, (-w) % 32, 0, (-h) % 32), mode="replicate")


def _l2n(desc):
    return desc / (np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8)


def _hub_dir():
    """torch-hub cache under the weights directory: the LightGlue release files (named as torch-hub names them,
    see cloud/jobs/003_weights_extra.job) and the DINOv2 code + weights that UniCeption loads through the hub."""
    d = os.path.join(WEIGHT_ROOT, "hub")
    if os.path.isdir(os.path.join(d, "checkpoints")):
        return d
    return None


class Matchers:
    """Loads only the requested methods.  ``match(method, img0, img1)`` returns (mkpts0, mkpts1), float32 (N, 2)
    pixel coordinates of the given images; ``extract(method, img, top_k)`` returns (keypoints, L2-normalised
    descriptors) for the sparse methods.  ``last_ms`` holds the GPU time of the last match."""

    def __init__(self, methods, device="cuda", top_k=2048, roma_variant=None, verbose=True):
        self.device, self.methods, self.models, self.top_k = device, list(methods), {}, top_k
        self.roma_variant = roma_variant or "outdoor"
        self.last_ms = 0.0
        for m in self.methods:
            if verbose:
                print(f"  loading {m} ...", flush=True)
            getattr(self, f"_load_{m}")()

    # -- loading ---------------------------------------------------------------------------------------------
    def _load_sift(self):
        self.models["sift"] = cv2.SIFT_create(nfeatures=8192)

    def _load_xfeat(self):
        from modules.xfeat import XFeat
        self.models["xfeat"] = XFeat().eval().to(self.device)

    _load_xfeat_star = _load_xfeat

    def _load_lightglue(self, method):
        import lightglue
        from lightglue import LightGlue
        hub = _hub_dir()
        if hub is not None:
            torch.hub.set_dir(hub)
        features = LIGHTGLUE_FEATURES[method]
        extractor = getattr(lightglue, {"superpoint": "SuperPoint", "disk": "DISK", "aliked": "ALIKED"}[features])
        self.models[f"{method}_ext"] = extractor(max_num_keypoints=self.top_k).eval().to(self.device)
        # no point pruning: it drops keypoints between layers, which the zero-retraining ego bias of
        # egomatch.conditioning.lightglue could not follow (early exit stays on)
        self.models[method] = LightGlue(features=features, width_confidence=-1).eval().to(self.device)

    def _load_sp_lg(self):
        self._load_lightglue("sp_lg")

    def _load_disk_lg(self):
        self._load_lightglue("disk_lg")

    def _load_aliked_lg(self):
        self._load_lightglue("aliked_lg")

    def _load_eloftr(self):
        from src.loftr import LoFTR, full_default_cfg
        m = LoFTR(config=deepcopy(full_default_cfg))
        sd = torch.load(os.path.join(WEIGHT_ROOT, "eloftr", "eloftr_outdoor.ckpt"), map_location="cpu")["state_dict"]
        m.load_state_dict(sd)
        self.models["eloftr"] = m.eval().to(self.device)

    def _load_eloftr_finetuned(self, method):
        """A fine-tuned copy of ELoFTR under its own name: the inference of ``eloftr`` with other weights."""
        path = os.environ.get(ELOFTR_FINETUNED[method], "")
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"{method}: set {ELOFTR_FINETUNED[method]} to the checkpoint of tools/zcode_finetune_eloftr.py")
        from src.loftr import LoFTR, full_default_cfg
        m = LoFTR(config=deepcopy(full_default_cfg))
        sd = torch.load(path, map_location="cpu")
        sd = sd.get("state_dict", sd)
        m.load_state_dict({(k[len("matcher."):] if k.startswith("matcher.") else k): v for k, v in sd.items()})
        self.models[method] = m.eval().to(self.device)

    def _load_eloftr_rollft(self):
        self._load_eloftr_finetuned("eloftr_rollft")

    def _load_eloftr_ft(self):
        self._load_eloftr_finetuned("eloftr_ft")

    def _load_ufm(self):
        tf32 = torch.backends.cuda.matmul.allow_tf32
        from uniflowmatch.models.ufm import UniFlowMatchConfidence
        # UFM's library turns TF32 on for the whole process when it is imported (UniCeption, transformer_blocks.py):
        # switch it back off, so that the other matchers and the decoupler keep full FP32 whatever the method list is
        hub = _hub_dir()
        original = torch.hub.load

        def local_first(repo_or_dir, model, *args, **kwargs):
            # UniCeption builds its DINOv2 through torch.hub.load("facebookresearch/dinov2", ...): that contacts
            # GitHub before it uses the cache (minutes, or a hang, on a poorly connected host) -- use the cached clone.
            local = os.path.join(hub, repo_or_dir.replace("/", "_", 1) + "_main")
            if hub and "dinov2" in repo_or_dir and os.path.isdir(local):
                return original(local, model, *args, source="local", **kwargs)
            return original(repo_or_dir, model, *args, **kwargs)

        torch.hub.load = local_first
        try:
            if hub is not None:
                torch.hub.set_dir(hub)
            self.models["ufm"] = UniFlowMatchConfidence.from_pretrained(os.path.join(WEIGHT_ROOT, "ufm_base")).eval().to(self.device)
        finally:
            torch.hub.load = original
            torch.backends.cuda.matmul.allow_tf32 = tf32

    def _load_roma(self):
        from romatch import roma_indoor, roma_outdoor
        variant = self.roma_variant
        settings = ROMA_SETTINGS[variant]
        weights = torch.load(os.path.join(WEIGHT_ROOT, "roma", f"roma_{variant}.pth"), map_location=self.device)
        hub = _hub_dir()
        if hub is not None:
            torch.hub.set_dir(hub)
        dino_path = os.path.join(WEIGHT_ROOT, "dinov2_vitl14", "dinov2_vitl14_pretrain.pth")
        dino = torch.load(dino_path, map_location=self.device) if os.path.isfile(dino_path) else None
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")          # RoMa refuses to start otherwise
        try:
            self.models["roma"] = (roma_outdoor if variant == "outdoor" else roma_indoor)(
                device=self.device, weights=weights, dinov2_weights=dino, coarse_res=settings["res"],
                upsample_res=settings["upsample"], symmetric=False, use_custom_corr=False)
        finally:
            torch.set_float32_matmul_precision(precision)

    # -- sparse features ---------------------------------------------------------------------------------------
    def extract(self, method, img, top_k=None):
        top_k = top_k or self.top_k
        if method == "sift":
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            kps, desc = self.models["sift"].detectAndCompute(gray, None)
            if not kps or desc is None:
                return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
            order = np.argsort([-kp.response for kp in kps])[:top_k]
            pts = np.array([kps[i].pt for i in order], np.float32)
            desc = desc[order].astype(np.float32)
            desc /= desc.sum(axis=1, keepdims=True) + 1e-8               # RootSIFT
            return pts, _l2n(np.sqrt(np.clip(desc, 0.0, None)))
        if method == "xfeat":
            with torch.inference_mode():
                out = self.models["xfeat"].detectAndCompute(img, top_k=top_k)[0]
            return out["keypoints"].float().cpu().numpy().astype(np.float32), _l2n(out["descriptors"].float().cpu().numpy().astype(np.float32))
        if method in LIGHTGLUE_FEATURES:
            with torch.inference_mode():
                feats = self.models[f"{method}_ext"].extract(to_torch_rgb(img, self.device))
            kpts = feats["keypoints"][0].float().cpu().numpy().astype(np.float32)
            scores = feats["keypoint_scores"][0].float().cpu().numpy()
            desc = feats["descriptors"][0].T.float().cpu().numpy().astype(np.float32)       # (D, N) -> (N, D)
            keep = scores > 0
            kpts, scores, desc = kpts[keep], scores[keep], desc[keep]
            order = np.argsort(-scores)[:top_k]
            return kpts[order], _l2n(desc[order])
        raise ValueError(f"extract not supported for {method}")

    def match_desc(self, desc0, desc1, pts0, pts1, ratio=0.8):
        """Ratio test + mutual check for L2-normalised descriptors (RootSIFT convention)."""
        if len(pts0) < 2 or len(pts1) < 2:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        d = 2.0 - 2.0 * desc0 @ desc1.T                                 # squared L2 of unit vectors
        idx = np.argpartition(d, 1, axis=1)[:, :2]
        best = d[np.arange(len(d)), idx[:, 0]]
        second = d[np.arange(len(d)), idx[:, 1]]
        fwd = np.where(best < ratio * ratio * second, idx[:, 0], -1)
        bwd = np.argmin(d, axis=0)
        keep = np.where((fwd >= 0) & (bwd[fwd] == np.arange(len(fwd))))[0]
        return pts0[keep], pts1[fwd[keep]]

    # -- matching ---------------------------------------------------------------------------------------------
    def match(self, method, img0, img1, top_k=None):
        """(mkpts0, mkpts1) float32 (N, 2) in pixels of ``img0`` / ``img1``."""
        top_k = top_k or self.top_k
        self._sync()
        start = time.perf_counter()
        k0, k1 = self._match(method, img0, img1, top_k)
        self._sync()
        self.last_ms = 1000.0 * (time.perf_counter() - start)
        return k0, k1

    def _sync(self):
        if self.device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def eloftr_conditioned(self):
        """The EfficientLoFTR with the zero-retraining coarse-matching hook (inert unless an ego bias is passed)."""
        if "eloftr_c" not in self.models:
            from ..conditioning.eloftr import make_ego_conditioned
            self.models["eloftr_c"] = make_ego_conditioned(self.models["eloftr"])
        return self.models["eloftr_c"]

    def lightglue_conditioned(self, method):
        """A LightGlue whose cross-attention layers add the ego bias of the running context (inert without one)."""
        if f"{method}_c" not in self.models:
            from ..conditioning.lightglue import make_ego_conditioned
            self.models[f"{method}_c"] = make_ego_conditioned(self.models[method])
        return self.models[f"{method}_c"]

    def feats(self, method, img):
        """Feature dict of a LightGlue keypoint extractor (keypoints in the pixels of ``img``)."""
        with torch.inference_mode():
            return self.models[f"{method}_ext"].extract(to_torch_rgb(img, self.device))

    def _match(self, method, img0, img1, top_k):
        empty = (np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32))
        if method == "sift":
            p0, d0 = self.extract("sift", img0, 4096)
            p1, d1 = self.extract("sift", img1, 4096)
            return self.match_desc(d0, d1, p0, p1, ratio=0.8)
        if method in XFEAT_KEYPOINTS:
            fn = self.models["xfeat"].match_xfeat_star if method == "xfeat_star" else self.models["xfeat"].match_xfeat
            with torch.inference_mode():
                mk0, mk1 = fn(img0, img1, top_k=XFEAT_KEYPOINTS[method])
            return np.asarray(mk0, np.float32).reshape(-1, 2), np.asarray(mk1, np.float32).reshape(-1, 2)
        if method in LIGHTGLUE_FEATURES:
            f0, f1 = self.feats(method, img0), self.feats(method, img1)
            if f0["keypoints"].shape[1] == 0 or f1["keypoints"].shape[1] == 0:      # e.g. a black rolled corner only
                return empty
            with torch.inference_mode():
                out = self.models[method]({"image0": f0, "image1": f1})
            m0 = out["matches0"][0]                                  # this LightGlue version returns matches only
            keep = m0 > -1
            k0 = f0["keypoints"][0][keep].float().cpu().numpy()
            k1 = f1["keypoints"][0][m0[keep]].float().cpu().numpy()
            return k0.astype(np.float32), k1.astype(np.float32)
        if method == "eloftr" or method in ELOFTR_FINETUNED:
            eloftr = self.models[method]
            t0, t1 = gray_tensor(img0, self.device), gray_tensor(img1, self.device)
            sizes = (t0.shape[2:], t1.shape[2:])
            batch = {"image0": _pad32(t0), "image1": _pad32(t1)}   # the coarse window attention strides 4 -> multiples of 32
            with torch.inference_mode():
                eloftr(batch)
            k0 = batch["mkpts0_f"].float().cpu().numpy().astype(np.float32).reshape(-1, 2)
            k1 = batch["mkpts1_f"].float().cpu().numpy().astype(np.float32).reshape(-1, 2)
            keep = ((k0[:, 0] >= 0) & (k0[:, 0] < sizes[0][1]) & (k0[:, 1] >= 0) & (k0[:, 1] < sizes[0][0])
                    & (k1[:, 0] >= 0) & (k1[:, 0] < sizes[1][1]) & (k1[:, 1] >= 0) & (k1[:, 1] < sizes[1][0]))
            return k0[keep], k1[keep]
        if method == "ufm":
            return self.ufm_matches(img0, img1, top_k=top_k)
        if method == "roma":
            return self.roma_matches(img0, img1, top_k=top_k)
        raise ValueError(f"unknown method {method}")

    def ufm_matches(self, img0, img1, top_k=None, min_covis=0.5):
        """Matches sampled on a grid from UFM's dense flow where the covisibility is high."""
        ufm = self.models["ufm"]
        h, w = img0.shape[:2]
        t0 = torch.from_numpy(np.ascontiguousarray(img0)).to(self.device)
        t1 = torch.from_numpy(np.ascontiguousarray(img1)).to(self.device)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True                # UFM's own numerics: its library enables TF32
        try:
            with torch.inference_mode():
                out = ufm.predict_correspondences_batched(source_image=t0, target_image=t1)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        flow = out.flow.flow_output[0].float().cpu().numpy()                  # (2, H, W)
        covis = out.covisibility.mask[0].float().cpu().numpy()
        step = max(4, min(h, w) // 48)
        ys, xs = np.arange(step // 2, h, step), np.arange(step // 2, w, step)
        gx, gy = np.meshgrid(xs, ys)
        gx, gy = gx.ravel(), gy.ravel()
        scores = covis[gy, gx]
        idx = np.where(scores > min_covis)[0]
        if len(idx) < 20:
            idx = np.argsort(-scores)[:200]
        elif len(idx) > (top_k or 1500):
            idx = idx[np.argsort(-scores[idx])[: (top_k or 1500)]]
        x0, y0 = gx[idx].astype(np.float32), gy[idx].astype(np.float32)
        x1 = x0 + flow[0, gy[idx], gx[idx]]
        y1 = y0 + flow[1, gy[idx], gx[idx]]
        return np.stack([x0, y0], 1), np.stack([x1, y1], 1)

    def roma_matches(self, img0, img1, top_k=None, num=5000):
        """RoMa on PIL images, as its own evaluation runs it (it resizes to its working resolution and normalises
        itself; tensor inputs are not supported together with its upsampled predictions).  The matches come back in
        normalised coordinates and are mapped to the pixels of the given images."""
        from PIL import Image
        roma = self.models["roma"]
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        cpu_state = torch.get_rng_state()
        gpu_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(0)                  # RoMa draws its matches with torch.multinomial: a fixed seed makes a run repeat
        try:
            with torch.inference_mode():
                warp, certainty = roma.match(Image.fromarray(np.ascontiguousarray(img0)), Image.fromarray(np.ascontiguousarray(img1)),
                                             batched=True)
                matches, _ = roma.sample(warp, certainty, num=top_k or num)
        finally:
            torch.set_float32_matmul_precision(precision)
            torch.set_rng_state(cpu_state)
            if gpu_state is not None:
                torch.cuda.set_rng_state_all(gpu_state)
        m = matches.float().cpu().numpy().reshape(-1, 4)                       # [x1, y1, x2, y2] in [-1, 1]
        H0, W0 = img0.shape[:2]
        H1, W1 = img1.shape[:2]
        px = np.stack([(m[:, 0] + 1) * W0 / 2, (m[:, 1] + 1) * H0 / 2, (m[:, 2] + 1) * W1 / 2, (m[:, 3] + 1) * H1 / 2], 1)
        return px[:, :2].astype(np.float32), px[:, 2:].astype(np.float32)
