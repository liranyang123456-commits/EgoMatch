"""Run a matcher that lives in its own repository / virtual environment on an exported pair set, and write its
matches; tools/bench_import.py (main environment) evaluates them.  This file only needs numpy, cv2 and torch.

    <other venv>/bin/python tools/external_match.py --dump <dir> --method mast3r --out matches.jsonl [--max-pairs 40]
    <other venv>/bin/python tools/external_match.py --dump <dir> --method dune_mast3r --weights <dune.pth> --out d.jsonl
    <other venv>/bin/python tools/external_match.py --dump <dir> --method romav2 --weights <romav2.0.1.pt> --out r.jsonl
    <steerers venv>/bin/python tools/external_match.py --dump <dir> --method steerers --device cuda --out s.jsonl
    <affine-steerers venv>/bin/python tools/external_match.py --dump <dir> --method affsteer --device cuda --out a.jsonl
    <loma venv>/bin/python tools/external_match.py --dump <dir> --method loma_r --weights <loma_R.pth> --out lr.jsonl
    <steerers venv>/bin/python tools/external_match.py --dump <dir> --method dedode --device cuda --out d.jsonl   (DeDoDe v2)
    <main venv>/bin/python tools/external_match.py --dump <dir> --method rift --out r.jsonl                (RIFT2, CPU)
    <matchanything venv>/bin/python tools/external_match.py --dump <dir> --method matchanything --out m.jsonl

Every method gets the two RGB images (H, W, 3) uint8 of the pair and the paths of their files, and returns
(kpts0, kpts1) float32 (N, 2) in the pixels of those images.  The output keeps roll, index, name and the timing of
every pair.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def no_hanging_downloads():
    """No network request of a model loader may block for good: ``urlopen`` gets a timeout where its caller gave none
    (torch.hub gives none; on 2026-12-05 its request to github.com in ``torch.hub.load("naver/dune", ...)`` waited for
    an answer that never came and blocked the external lane for two hours).  The timeout is per receive, so a slow but
    living download goes on."""
    import urllib.request
    default = float(os.environ.get("EGOMATCH_NET_TIMEOUT", "60"))

    def with_timeout(original):
        def urlopen(url, *args, **kwargs):
            kwargs.setdefault("timeout", default)
            return original(url, *args, **kwargs)
        return urlopen
    urllib.request.urlopen = with_timeout(urllib.request.urlopen)
    import torch.hub
    torch.hub.urlopen = with_timeout(torch.hub.urlopen)                 # imported by name there: its own reference


def _dune_offline(torch):
    """DUNE-MASt3R builds its backbone with ``torch.hub.load("naver/dune", name)``, which asks github.com whether the
    cached copy is current -- use the copy under ``EGOMATCH_REPOS/dune`` and the torch-hub directory of the workspace
    weights instead (both survive a restart of the container, ``~/.cache`` does not).  Without those two the call is
    left as it is and only carries the timeout of ``no_hanging_downloads``."""
    repos = Path(os.environ.get("EGOMATCH_REPOS") or "/data/egomatch_work/repos")
    local, hub_dir = repos / "dune", repos.parent / "weights" / "hub"
    if not (local.is_dir() and (hub_dir / "checkpoints" / "dune" / "dune_vitbase14_448_paper.pth").is_file()):
        print("DUNE: no local copy under", repos, "-- torch.hub loads naver/dune as the upstream code does", flush=True)
        return
    torch.hub.set_dir(str(hub_dir))
    original = torch.hub.load

    def load(repo, *names, **kwargs):
        return original(str(local), *names, source="local", **kwargs) if repo == "naver/dune" else original(repo, *names, **kwargs)
    torch.hub.load = load


class Mast3R:
    """MASt3R (naver/mast3r) as its README uses it for matching: both images on a 512-px long edge rounded to multiples of
    16 (``dust3r.utils.image.load_images``), dense descriptors from ``dust3r.inference.inference``, reciprocal nearest
    neighbours in descriptor space seeded from an 8-pixel grid (``mast3r.fast_nn.fast_reciprocal_NNs``), a 3-pixel
    border dropped.  ``variant="dune"`` is DUNE-MASt3R (CVPR 2025): the same code with the DUNE backbone, image size
    518 in multiples of 14, loaded with ``load_dune_mast3r_model`` from a local copy of naver/dune (``_dune_offline``).
    Square images are taken whole (``square_ok=True``), as the reference sample of the README does for DUNE.
    The image FILES of the pair are needed (the loaders read them), the returned matches are in the pixels of the
    images given."""

    def __init__(self, weights=None, device="cuda", variant="mast3r"):
        import torch
        self.torch, self.device, self.variant = torch, device, variant
        import mast3r.utils.path_to_dust3r  # noqa: F401  (puts the dust3r repository on the path)
        from dust3r.inference import inference
        from dust3r.utils.image import load_images
        from dust3r.image_pairs import make_pairs
        from mast3r.fast_nn import fast_reciprocal_NNs
        import mast3r.model as M
        maker = getattr(M, "AsymmetricMASt3R", None) or M.ASRMaker                   # renamed between repository versions
        load_dune_mast3r_model = M.load_dune_mast3r_model
        self.inference, self.load_images, self.fast_nn = inference, load_images, fast_reciprocal_NNs
        self.make_pairs, self.keep_geometry = make_pairs, False             # keep_geometry: --geometry needs both directions
        if variant == "mast3r":
            self.long_side, self.patch_size = 512, 16
            name = weights or "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
            self.model = maker.from_pretrained(name).to(device)
        else:
            self.long_side, self.patch_size = 518, 14
            if not weights:
                raise ValueError("the DUNE-MASt3R checkpoint path is needed (--weights)")
            _dune_offline(torch)
            self.model = load_dune_mast3r_model(weights, device, verbose=False).to(device)
        self.model.eval()

    def match(self, img0, img1, paths=None):
        torch = self.torch
        if paths is None:
            raise ValueError("MASt3R reads the image files of the exported pair")
        # square_ok=True: the loader of dust3r crops square images to 4:3 by default (halfw * 3/4 is no multiple of the
        # patch 14 for DUNE, and the square canvases of MegaDepth lost a quarter of their height for MASt3R); the
        # reference sample for DUNE+MASt3R passes square_ok=True.
        images = self.load_images([str(p) for p in paths], size=self.long_side, patch_size=self.patch_size, square_ok=True,
                                  verbose=False)
        sync = (lambda: torch.cuda.synchronize()) if str(self.device) != "cpu" else (lambda: None)
        if self.keep_geometry:       # the pair and its reverse: dust3r's global alignment (geometry()) needs both directions
            pairs = self.make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
        else:
            pairs = [tuple(images)]
        sync()
        start = time.perf_counter()
        output = self.inference(pairs, self.model, self.device, batch_size=1, verbose=False)
        view1, pred1 = output["view1"], output["pred1"]
        view2, pred2 = output["view2"], output["pred2"]
        sync()
        ms = 1000.0 * (time.perf_counter() - start)
        idx = view1["idx"]
        e = (idx.tolist() if hasattr(idx, "tolist") else list(idx)).index(0) if self.keep_geometry else 0   # (image 1, image 0) comes first
        desc1, desc2 = pred1["desc"][e].detach(), pred2["desc"][e].detach()
        m0, m1 = self.fast_nn(desc1, desc2, subsample_or_initxy1=8, device=self.device, dist="dot", block_size=2 ** 13)
        h0, w0 = view1["true_shape"][e].tolist()                                   # (x, y) indices of the resized images
        h1, w1 = view2["true_shape"][e].tolist()
        good = ((m0[:, 0] >= 3) & (m0[:, 0] < w0 - 3) & (m0[:, 1] >= 3) & (m0[:, 1] < h0 - 3)
                & (m1[:, 0] >= 3) & (m1[:, 0] < w1 - 3) & (m1[:, 1] >= 3) & (m1[:, 1] < h1 - 3))
        m0, m1 = m0[good].astype(np.float64), m1[good].astype(np.float64)
        H0, W0 = img0.shape[:2]
        H1, W1 = img1.shape[:2]

        def back(m, w, h, W, H):                                                  # pixel centres of the resized image -> of the pair
            return np.stack([(m[:, 0] + 0.5) * (W / w) - 0.5, (m[:, 1] + 0.5) * (H / h) - 0.5], 1)
        k0, k1 = back(m0, w0, h0, W0, H0), back(m1, w1, h1, W1, H1)
        self._output = output                                              # for geometry()
        return k0.astype(np.float32), k1.astype(np.float32), ms

    def geometry(self):
        """The geometry of the last pair from dust3r's global alignment of its two views, the PointCloudOptimizer of the
        repository's demo (``cloud_opt/base_opt.py``: ``compute_global_alignment``) with its settings: the poses initialised
        from the point maps and PnP on a minimum spanning tree, then 300 Adam steps of the confidence-weighted L1 between
        the depth maps of both cameras -- reprojected with the poses and focals that are optimised -- and the pairwise
        point maps of both directions.  Returns ``R``, ``t`` (X_cam1 = R X_cam0 + t, ``t`` in the unit of the depth; a rigid
        change of the world frame leaves it unchanged), the depth of image 0 with its confidence and the aligned intrinsics
        ``K0``, ``K1``, at the resolution of the network.  A two-image scene has no pose in the pairwise predictions
        themselves: its points are given in the frame of the other camera."""
        from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
        from dust3r.utils.geometry import inv
        scene = global_aligner(self._output, device=self.device, mode=GlobalAlignerMode.PointCloudOptimizer, verbose=False)
        scene.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=0.01)
        with self.torch.no_grad():
            poses = scene.get_im_poses()                                   # (2, 4, 4) camera-to-world
            rel = inv(poses[1]) @ poses[0]                                 # camera 1 from camera 0: X_cam1 = rel @ X_cam0
            out = {"R": rel[:3, :3], "t": rel[:3, 3], "depth": scene.get_depthmaps()[0], "conf": scene.im_conf[0]}
            K = scene.get_intrinsics()
            out.update({"K0": K[0], "K1": K[1]})
        return {k: v.detach().float().cpu().numpy() for k, v in out.items()}   # pixel centres at integer coordinates


class RoMaV2:
    """RoMa v2 ("RoMa v2: Harder Better Faster Denser Feature Matching", arXiv 2511.15706) with the setting its authors
    use for ScanNet-1500 and MegaDepth-1500 (images resampled to 800 by ``match`` and refined at 1024, bidirectional,
    balanced sampling), ``samples`` correspondences from ``sample`` (seeded per pair), pixel coordinates through its
    own ``to_pixel_coordinates`` (image edges at 0 and W) shifted to pixel centres.  Needs its own virtual environment.
    ``weights`` is the released file romav2.0.1.pt and ``EGOMATCH_DINOV3_DIR`` the clone of the DINOv3 repository at
    the commit RoMaV2 pins (the host cannot reach GitHub or Hugging Face)."""

    def __init__(self, weights=None, device="cuda", samples=5000, setting="scannet1500"):
        import torch
        self.torch, self.device, self.samples = torch, device, samples
        torch.set_float32_matmul_precision("highest")
        hub_load = torch.hub.load
        dinov3 = os.environ.get("EGOMATCH_DINOV3_DIR")

        def load(repo_or_dir, *a, **kw):
            if dinov3 and "facebookresearch/dinov3" in str(repo_or_dir):
                repo_or_dir, kw["source"] = dinov3, "local"
            return hub_load(repo_or_dir, *a, **kw)
        torch.hub.load = load
        url_load = torch.hub.load_state_dict_from_url

        def from_url(url, *a, **kw):
            if not (weights and str(url).endswith("romav2.0.1.pt")):                   # the same file, read locally
                return url_load(url, *a, **kw)
            return torch.load(weights, map_location=kw.get("map_location"), weights_only=True)
        torch.hub.load_state_dict_from_url = from_url
        from romav2 import RoMaV2 as Model
        self.model = Model().to(device)
        self.model.apply_setting(setting)

    def match(self, img0, img1, paths=None):
        torch = self.torch
        H0, W0 = img0.shape[:2]
        H1, W1 = img1.shape[:2]
        images = [np.ascontiguousarray(im) for im in (img0, img1)]                   # uint8 HWC arrays; /255 inside
        torch.manual_seed(sum(map(ord, str(paths[0]))) % (2 ** 31) if paths else 0)              # sample() draws with multinomial
        torch.cuda.synchronize()
        start = time.perf_counter()
        preds = self.model.match(images[0], images[1])
        matches, _, _, _ = self.model.sample(preds, self.samples)
        k0, k1 = self.model.to_pixel_coordinates(matches, H0, W0, H1, W1)
        torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - start)
        return (k0 - 0.5).cpu().numpy().astype(np.float32), (k1 - 0.5).cpu().numpy().astype(np.float32), ms


class OmniGlue:
    """OmniGlue ("OmniGlue: Generalizable Feature Matching with Foundation Model Guidance", CVPR 2024) in its own virtual
    environment: the TensorFlow matcher, SuperPoint and a CPU torch DINOv2 ViT-B/14, used as the repository's demo uses
    them (RGB uint8 arrays; keypoints in pixel centres of the images it is given).  Runs on the host cores only, with
    ``EGOMATCH_CPU_THREADS`` threads; ``weights`` is the directory holding ``og_export/`` and ``sp_v6/``.  The repository
    ``EGOMATCH_REPOS/omniglue`` is put on the path itself (its root for ``third_party`` and its ``src``)."""

    def __init__(self, weights=None, device="cpu", **_):
        import sys
        import torch
        torch.set_num_threads(int(os.environ.get("EGOMATCH_CPU_THREADS", "6")))
        repo = os.path.join(os.environ["EGOMATCH_REPOS"], "omniglue")
        for path in (repo, os.path.join(repo, "src")):                            # third_party.dinov2, omniglue
            if path not in sys.path:
                sys.path.insert(0, path)
        import omniglue  # noqa: F401
        w = weights or os.path.join(os.environ["EGOMATCH_WEIGHTS"], "omniglue")
        dino = os.environ.get("EGOMATCH_DINOV2_CKPT") or os.path.join(os.environ["EGOMATCH_WEIGHTS"], "dinov2_vitb14", "dinov2_vitb14_pretrain.pth")
        self.model = omniglue.OmniGlue(og_export=os.path.join(w, "og_export"), sp_export=os.path.join(w, "sp_v6"), dino_export=dino)

    def match(self, img0, img1, paths=None):
        start = time.perf_counter()
        k0, k1, _ = self.model.FindMatches(np.ascontiguousarray(img0), np.ascontiguousarray(img1))
        return (np.asarray(k0, np.float32).reshape(-1, 2), np.asarray(k1, np.float32).reshape(-1, 2), 1000.0 * (time.perf_counter() - start))


class Steerers:
    """Steerers ("Steerers: A Framework for Rotation Equivariant Keypoint Descriptors", CVPR 2024) used as its README
    shows: DeDoDe detector-L, DeDoDe descriptor-B with the steerer its authors trained with it (``setting="c8"`` is the
    one the README recommends, an SO(2) steerer discretised to eight turns; ``"c4"`` the quarter-turn permutation
    model), ``num_keypoints`` per image (10 000, as the README; with the 2048 of the sparse baselines the pose AUC@5
    on ScanNet-1500 was 11.5 instead of 17.0 on a 15-pair check) and the repository's max-similarity matcher
    (normalised descriptions, inverse temperature 20, threshold 0.01).  The
    images are ImageNet-normalised as DeDoDe's ``read_image`` does; the keypoints come out normalised and go through
    the repository's ``to_pixel_coords`` (pixel i at i + 1/2) less ``shift``, the bench counting pixel i at i.
    ``device="cpu"`` uses ``EGOMATCH_CPU_THREADS`` threads and needs CUDA to be hidden (``CUDA_VISIBLE_DEVICES=""``):
    DeDoDe's keypoint sampler takes its device when it is imported.  ``weights`` is the directory of the six released
    files.  Environment: EGOMATCH_STEERERS_KEYPOINTS, EGOMATCH_STEERERS_SETTING, EGOMATCH_STEERERS_SHIFT,
    EGOMATCH_STEERERS_MATCHER=nn (diagnostic: mutual nearest neighbours without the steerer)."""

    def __init__(self, weights=None, device="cpu", num_keypoints=None, setting=None, shift=None):
        import torch
        self.torch, self.device = torch, device
        if device == "cpu":
            if torch.cuda.is_available():
                raise RuntimeError("DeDoDe's keypoint sampler is bound to the GPU it sees at import time: run the CPU path with CUDA_VISIBLE_DEVICES=''")
            torch.set_num_threads(int(os.environ.get("EGOMATCH_CPU_THREADS", "8")))
        self.num_keypoints = int(num_keypoints or os.environ.get("EGOMATCH_STEERERS_KEYPOINTS", 10000))
        setting = setting or os.environ.get("EGOMATCH_STEERERS_SETTING", "c8")
        self.shift = float(os.environ.get("EGOMATCH_STEERERS_SHIFT", 0.5) if shift is None else shift)
        self.nn = os.environ.get("EGOMATCH_STEERERS_MATCHER", "maxsim") == "nn"    # diagnostic: plain mutual nearest neighbours
        from DeDoDe import dedode_detector_L, dedode_descriptor_B  # noqa: F401  (PYTHONPATH: the DeDoDe clone)
        from rotation_steerers.steerers import DiscreteSteerer
        from rotation_steerers.matchers.max_similarity import MaxSimilarityMatcher
        w = weights or os.path.join(os.environ["EGOMATCH_WEIGHTS"], "steerers")

        def load(name):                                                             # the files are plain state dicts
            return torch.load(os.path.join(w, name), map_location="cpu", weights_only=True)
        self.detector = dedode_detector_L(device=device, weights=load("dedode_detector_L.pth")).eval()
        if setting == "c8":
            order = 8
            generator = torch.matrix_exp((2 * math.pi / order) * load("B_SO2_Spread_steerer_setting_B.pth"))
            descriptor = "B_SO2_Spread_descriptor_setting_B.pth"
        elif setting == "c4":
            order, generator = 4, load("B_C4_Perm_steerer_setting_C.pth")
            descriptor = "B_C4_Perm_descriptor_setting_C.pth"
        else:
            raise ValueError(f"unknown Steerers setting {setting!r} (c8 or c4)")
        self.descriptor = dedode_descriptor_B(device=device, weights=load(descriptor)).eval()
        self.matcher = MaxSimilarityMatcher(steerer=DiscreteSteerer(generator=generator).to(device), steerer_order=order)

    def _batch(self, img):
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        return {"image": ((x[None] - mean) / std)}

    def match(self, img0, img1, paths=None):
        torch = self.torch
        sync = torch.cuda.synchronize if self.device != "cpu" else (lambda: None)
        sync()
        start = time.perf_counter()
        b0, b1 = self._batch(img0), self._batch(img1)
        d0 = self.detector.detect(b0, num_keypoints=self.num_keypoints)
        d1 = self.detector.detect(b1, num_keypoints=self.num_keypoints)
        e0 = self.descriptor.describe_keypoints(b0, d0["keypoints"])["descriptions"]
        e1 = self.descriptor.describe_keypoints(b1, d1["keypoints"])["descriptions"]
        if self.nn:                                                # mutual nearest neighbours of the descriptions, no steerer:
            k0, k1 = d0["keypoints"], d1["keypoints"]                # a check of the geometry (coordinates, shift) on its own
            e0, e1 = (e[0] if e.dim() == 3 else e for e in (e0, e1))  # descriptions come batched: (1, N, D)
            sim = torch.einsum("id,jd->ij", torch.nn.functional.normalize(e0, dim=-1), torch.nn.functional.normalize(e1, dim=-1))
            nn12, nn21 = sim.argmax(1), sim.argmax(0)
            keep = nn21[nn12] == torch.arange(len(nn12), device=sim.device)
            i0 = torch.nonzero(keep).squeeze(1)
            m0, m1 = (k0[:, i0], k1[:, nn12[keep]]) if k0.dim() == 3 else (k0[i0], k1[nn12[keep]])
        else:
            m0, m1, _ = self.matcher.match(d0["keypoints"], e0, d1["keypoints"], e1, P_A=d0["confidence"], P_B=d1["confidence"],
                                           normalize=True, inv_temp=20, threshold=0.01)
        h0, w0 = img0.shape[:2]
        h1, w1 = img1.shape[:2]
        m0, m1 = self.matcher.to_pixel_coords(m0, m1, h0, w0, h1, w1)
        sync()
        ms = 1000.0 * (time.perf_counter() - start)
        return ((m0 - self.shift).cpu().numpy().astype(np.float32), (m1 - self.shift).cpu().numpy().astype(np.float32), ms)


class AffSteerers(Steerers):
    """Affine steerers ("Affine Steerers for Structured Keypoint Description", ECCV 2024), the affine generalisation of
    Steerers, as the README of the repository (georg-bn/affine-steerers) uses it: the DeDoDe detector-L of its release
    (``dedode_detector_C4.pth``), the AffEqui descriptor with its affine steerer and the repository's max-similarity
    matcher (descriptions not normalised, inverse temperature 5, threshold 0.01) over eight prototype affines, the turns
    of 45 degrees -- the "ordinary training" model of the README, whose descriptors are steerable for affine
    transformations.  ``variant="equi_G"`` is the descriptor on VGG and DINOv2-L, ``"equi_B"`` the one on VGG alone.
    Both images go to the detector and the descriptor on the canvas of the README, 784 x 784, and the keypoints come back
    to the pixels of the pair through the repository's ``to_pixel_coords`` less ``shift``.
    Images, keypoints and coordinates as Steerers; the repository is put on PYTHONPATH, nothing of it is installed.
    ``weights`` is the directory of the release files and of ``dinov2_vitl14_pretrain.pth`` (the backbone is loaded from
    it, so that nothing is downloaded at run time)."""

    def __init__(self, weights=None, device="cpu", num_keypoints=None, variant=None, shift=None):
        import torch
        self.torch, self.device = torch, device
        if device == "cpu":
            if torch.cuda.is_available():
                raise RuntimeError("DeDoDe's keypoint sampler is bound to the GPU it sees at import time: run the CPU path with CUDA_VISIBLE_DEVICES=''")
            torch.set_num_threads(int(os.environ.get("EGOMATCH_CPU_THREADS", "8")))
        self.num_keypoints = int(num_keypoints or os.environ.get("EGOMATCH_STEERERS_KEYPOINTS", 10000))
        self.shift = float(os.environ.get("EGOMATCH_STEERERS_SHIFT", 0.5) if shift is None else shift)
        kind, size = (variant or "equi_G").split("_")
        if kind != "equi" or size not in ("B", "G"):
            raise ValueError(f"unknown affine-steerer variant {variant!r} (equi_B or equi_G)")
        w = weights or os.path.join(os.environ["EGOMATCH_WEIGHTS"], "affsteer")
        from affine_steerers import dedode_descriptor_B, dedode_descriptor_G, dedode_detector_L
        from affine_steerers.matchers.dual_softmax_matcher import MaxSimilarityMatcher
        from affine_steerers.steerers import SteererSpread
        from affine_steerers.utils import build_affine

        def load(name):                                                             # the files are plain state dicts
            return torch.load(os.path.join(w, name), map_location="cpu", weights_only=True)
        self.detector = dedode_detector_L(device=device, weights=load("dedode_detector_C4.pth")).eval()
        maker = dedode_descriptor_G if size == "G" else dedode_descriptor_B
        extra = {"dinov2_weights": load("dinov2_vitl14_pretrain.pth")} if size == "G" else {}
        self.descriptor = maker(device=device, weights=load(f"descriptor_aff_{kind}_{size}.pth"), **extra).eval()
        sd = load(f"steerer_aff_{kind}_{size}.pth")                                # saved from CUDA tensors: mapped to the CPU
        self.steerer = SteererSpread(                 # the construction of the repository's load_default_steerer, which loads without map_location
            feat_dim=256, max_order=4, normalize=True, normalize_only_higher=False, fix_order_1_scalings=False,
            max_determinant_scaling=None, block_diag_rot=False, block_diag_optimal_scalings=False,
            learnable_determinant_scaling=True, learnable_basis=True, learnable_reference_direction=False,
            use_prototype_affines="prototype_affines" in sd,
            prototype_affines_init=[torch.eye(2) for _ in range(sd["prototype_affines"].shape[0])] if "prototype_affines" in sd else None)
        self.steerer.load_state_dict(sd)
        self.steerer = self.steerer.to(device).eval()
        self.steerer.use_prototype_affines = True                                   # as the README
        prototypes = torch.stack(
            [build_affine(angle_1=0.0, dilation_1=1.0, dilation_2=1.0, angle_2=r * 2 * math.pi / 8) for r in range(8)],
            dim=0).to(device)
        if "prototype_affines" in self.steerer._parameters:                        # a registered parameter keeps its type
            self.steerer.prototype_affines = torch.nn.Parameter(prototypes, requires_grad=False)
        else:
            self.steerer.prototype_affines = prototypes
        self.matcher = MaxSimilarityMatcher(steerer=self.steerer, normalize=False, inv_temp=5, threshold=0.01)
        self.canvas = (784, 784)                                                    # (W, H): the README's canvas, 56 DINOv2 patches

    def match(self, img0, img1, paths=None):
        torch = self.torch
        sync = torch.cuda.synchronize if self.device != "cpu" else (lambda: None)
        sync()
        start = time.perf_counter()
        h0, w0 = img0.shape[:2]                                                     # both images on the canvas of the README (784 x 784), a multiple
        h1, w1 = img1.shape[:2]                                                     # of the DINOv2 patch of 14; the keypoints come back to the pair
        b0 = self._batch(cv2.resize(img0, self.canvas, interpolation=cv2.INTER_AREA))
        b1 = self._batch(cv2.resize(img1, self.canvas, interpolation=cv2.INTER_AREA))
        d0 = self.detector.detect(b0, num_keypoints=self.num_keypoints)
        d1 = self.detector.detect(b1, num_keypoints=self.num_keypoints)
        e0 = self.descriptor.describe_keypoints(b0, d0["keypoints"])["descriptions"]      # (1, N, D): the matcher is batched
        e1 = self.descriptor.describe_keypoints(b1, d1["keypoints"])["descriptions"]
        m0, m1, _ = self.matcher.match(d0["keypoints"], e0, d1["keypoints"], e1, P_A=d0["confidence"], P_B=d1["confidence"])
        m0, m1 = self.matcher.to_pixel_coords(m0, m1, h0, w0, h1, w1)
        sync()
        ms = 1000.0 * (time.perf_counter() - start)
        return ((m0 - self.shift).cpu().numpy().astype(np.float32), (m1 - self.shift).cpu().numpy().astype(np.float32), ms)


class LoMa:
    """LoMa ("LoMa: Local Feature Matching Revisited", ECCV 2026) as its README uses it: the image FILES of the pair --
    its detector resizes them to a 1024-px long side, its descriptor to 784 x 784 --, 2048 keypoints and the
    LightGlue-style matcher with its threshold 0.1.  The keypoints come out normalised and go through the repository's
    ``to_pixel_coords`` (pixel i at i + 1/2) less ``shift``, the bench counting pixel i at i.  ``variant="r"`` is LoMa-R,
    the same matcher trained with full rotation augmentation ("Who Handles Orientation?").  Needs its own virtual
    environment; ``device="cpu"`` needs CUDA hidden (the package binds its device when imported).  ``weights`` is the
    released file; the package also asks by URL for the DaD detector's ``dad.pth`` next to it and for the DINOv2 ViT-L
    of its descriptor under ``EGOMATCH_WEIGHTS/hub/checkpoints`` -- both are read from disk.  Environment:
    EGOMATCH_LOMA_SHIFT."""

    def __init__(self, weights=None, device="cuda", variant="b", shift=None):
        import torch
        self.torch, self.device = torch, device
        if device == "cpu":
            if torch.cuda.is_available():
                raise RuntimeError("LoMa binds its device when imported: run the CPU path with CUDA_VISIBLE_DEVICES=''")
            torch.set_num_threads(int(os.environ.get("EGOMATCH_CPU_THREADS", "8")))
        self.shift = float(os.environ.get("EGOMATCH_LOMA_SHIFT", 0.5) if shift is None else shift)
        from loma.loma import LoMa as Model, LoMaB, LoMaR  # noqa: F401  (PYTHONPATH: the LoMa clone's src)
        weights = weights or os.path.join(os.environ["EGOMATCH_WEIGHTS"], "loma", {"b": "loma_B.pt", "r": "loma_R.pth"}[variant])
        folder = os.path.dirname(weights)
        local = {                                                                        # the package fetches three files by URL:
            os.path.basename(weights): weights,                                          # the matcher itself,
            "dad.pth": os.path.join(folder, "dad.pth"),                                  # the DaD detector it is built on,
            "dinov2_vitl14_pretrain.pth": os.path.join(os.environ["EGOMATCH_WEIGHTS"], "hub", "checkpoints", "dinov2_vitl14_pretrain.pth"),
        }                                                                                 # and the DINOv2 ViT-L of its descriptor
        hub = torch.hub.load_state_dict_from_url

        def from_url(url, *a, **kw):                                                      # served from disk: the host cannot reach them
            name = str(url).rsplit("/", 1)[-1]
            if name not in local or not os.path.isfile(local[name]):
                raise RuntimeError(f"LoMa asks for {url} and there is no local copy of it")
            return torch.load(local[name], map_location=kw.get("map_location", "cpu"), weights_only=True)
        torch.hub.load_state_dict_from_url = from_url
        try:
            self.model = Model({"b": LoMaB, "r": LoMaR}[variant]())
        finally:
            torch.hub.load_state_dict_from_url = hub

    def match(self, img0, img1, paths=None):
        torch = self.torch
        if paths is None:
            raise ValueError("LoMa reads the image files of the exported pair")
        sync = torch.cuda.synchronize if self.device != "cpu" else (lambda: None)
        sync()
        start = time.perf_counter()
        k0, k1 = self.model.match(str(paths[0]), str(paths[1]))
        sync()
        ms = 1000.0 * (time.perf_counter() - start)
        return (np.asarray(k0, np.float32).reshape(-1, 2) - self.shift, np.asarray(k1, np.float32).reshape(-1, 2) - self.shift, ms)


class VGGT:
    """VGGT (CVPR 2025, "VGGT: Visual Geometry Grounded Transformer", Wang et al.) on the image FILES of the pair.
    Preprocessing as the repository's ``load_and_preprocess_images(mode="pad")``: the largest side 518 px, the other
    side a multiple of 14, white padding to 518 x 518.  ``match`` tracks a grid of image 0 into image 1 (track head);
    ``geometry`` is the camera head's relative pose (translation in the unit of the depth head) with the depth of
    image 0 and its confidence, for tools/run_bench.py --prior.  Weights: ``--weights <dir>`` or
    $EGOMATCH_WEIGHTS/vggt with config.json and model.safetensors of facebook/VGGT-1B."""

    def __init__(self, weights=None, device="cuda", **_):
        import torch
        from safetensors.torch import load_file
        from vggt.models.vggt import VGGT as Model
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        self.torch, self.device = torch, device
        self.decode_pose = pose_encoding_to_extri_intri
        folder = weights or os.path.join(os.environ["EGOMATCH_WEIGHTS"], "vggt")
        cfg = json.load(open(os.path.join(folder, "config.json")))
        self.model = Model(img_size=cfg.get("img_size", 518), patch_size=cfg.get("patch_size", 14), embed_dim=cfg.get("embed_dim", 1024))
        missing, unexpected = self.model.load_state_dict(load_file(os.path.join(folder, "model.safetensors")), strict=False)
        if [k for k in missing if "track" not in k] or unexpected:
            raise RuntimeError(f"VGGT weights do not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
        self.model.eval().to(device)
        self.grid = int(os.environ.get("EGOMATCH_VGGT_GRID", 16))
        self.vis_thresh = float(os.environ.get("EGOMATCH_VGGT_VIS", 0.2))         # a visibility PROBABILITY: the threshold of the repository's demo_colmap.py
        self.conf_thresh = float(os.environ.get("EGOMATCH_VGGT_CONF", 0.0))      # the repository does not threshold the confidence there
        self._pred, self._maps = None, None

    def _load(self, path):
        torch = self.torch
        from PIL import Image
        img = Image.open(str(path)).convert("RGB")
        w, h = img.size
        if w >= h:
            nw, nh = 518, max(14, round(h * (518 / w) / 14) * 14)
        else:
            nh, nw = 518, max(14, round(w * (518 / h) / 14) * 14)
        x = torch.from_numpy(np.array(img.resize((nw, nh), Image.Resampling.BICUBIC))).permute(2, 0, 1).float() / 255.0
        pl, pt = (518 - nw) // 2, (518 - nh) // 2
        return torch.nn.functional.pad(x, (pl, 518 - nw - pl, pt, 518 - nh - pt), value=1.0), (nw, nh, pl, pt)

    def _grid(self, map0):
        nw, nh, pl, pt = map0
        us = np.arange(pl + self.grid / 2.0, pl + nw, self.grid)
        vs = np.arange(pt + self.grid / 2.0, pt + nh, self.grid)
        return np.stack(np.meshgrid(us, vs), -1).reshape(-1, 2).astype(np.float64)

    def match(self, img0, img1, paths=None):
        torch = self.torch
        if paths is None:
            raise ValueError("VGGT reads the image files of the exported pair")
        x0, m0 = self._load(paths[0])
        x1, m1 = self._load(paths[1])
        images = torch.stack([x0, x1]).to(self.device)
        q = self._grid(m0)
        query = torch.from_numpy(q.astype(np.float32))[None].to(self.device)
        if self.device != "cpu":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device != "cpu"):
            pred = self.model(images, query_points=query)
        if self.device != "cpu":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - start)
        self._pred, self._maps = pred, (m0, m1)
        track = pred["track"][0, 1].float().cpu().numpy().astype(np.float64)
        keep = (pred["vis"][0, 1].float().cpu().numpy() > self.vis_thresh) & \
            (pred["conf"][0, 1].float().cpu().numpy() > self.conf_thresh)
        (nw, nh, pl, pt), (nw1, nh1, pl1, pt1) = (m0, m1)
        H0, W0 = img0.shape[:2]
        H1, W1 = img1.shape[:2]
        k0 = np.stack([(q[:, 0] - pl + 0.5) * (W0 / nw) - 0.5, (q[:, 1] - pt + 0.5) * (H0 / nh) - 0.5], 1)
        k1 = np.stack([(track[:, 0] - pl1 + 0.5) * (W1 / nw1) - 0.5, (track[:, 1] - pt1 + 0.5) * (H1 / nh1) - 0.5], 1)
        return k0[keep].astype(np.float32), k1[keep].astype(np.float32), ms

    def geometry(self):
        """The camera head's relative pose (``R``, ``t``: X_cam1 = R X_cam0 + t, ``t`` in the unit of the depth head) with
        the depth of image 0 and its confidence, and the camera head's intrinsics (field of view of the pose encoding,
        principal point at the centre of the padded image) moved to the crop of the image, pixel centres at integer
        coordinates."""
        pred, maps = self._pred, self._maps
        ext, intr = self.decode_pose(pred["pose_enc"].float(), pred["depth"].shape[-3:-1])
        e = ext[0].cpu().numpy()
        R = e[1][:, :3] @ e[0][:, :3].T
        t = e[1][:, 3] - R @ e[0][:, 3]
        depth = pred["depth"][0, 0, :, :, 0].float().cpu().numpy()
        conf = pred["depth_conf"][0, 0].float().cpu().numpy()
        (nw, nh, pl, pt), _ = maps
        out = {"R": R, "t": t, "depth": depth[pt:pt + nh, pl:pl + nw], "conf": conf[pt:pt + nh, pl:pl + nw]}
        if intr is not None:
            for i, (nwi, nhi, pli, pti) in enumerate(maps):
                K = intr[0, i].float().cpu().numpy().copy()
                K[0, 2] -= pli + 0.5
                K[1, 2] -= pti + 0.5
                out[f"K{i}"] = K
        return out


class DeDoDeV2:
    """DeDoDe v2 ("DeDoDe v2: Analyzing and Improving the DeDoDe Keypoint Detector", Edstedt et al., arXiv 2404.08928: the
    detector L with the new training recipe; the descriptor B of DeDoDe, 3DV 2023) with the repository's dual-softmax
    matcher, as its README shows (normalised descriptions, inverse temperature 20, threshold 0.1 -- "increasing threshold ->
    fewer matches, fewer outliers").  LightGlue is released for SuperPoint, DISK, ALIKED, SIFT and DoG-HardNet only, so there
    are no LightGlue weights for DeDoDe descriptions: "DeDoDe v2 + LightGlue" cannot be run from released weights, and the
    rotation-robust DeDoDe of the Steerers paper is method ``steerers``.  Upstream code (Parskatt/DeDoDe) on PYTHONPATH; the
    images are ImageNet-normalised as the repository's ``read_image`` does, at their own size; ``num_keypoints`` per image
    (10 000, as the README: see ``steerers``); the keypoints come out normalised and go through the repository's
    ``to_pixel_coords`` (pixel i at i + 1/2) less ``shift``, the bench counting pixel i at i.
    ``device="cpu"`` needs CUDA to be hidden (``CUDA_VISIBLE_DEVICES=""``: DeDoDe's keypoint sampler takes its device when it
    is imported).  ``weights`` is the directory of ``dedode_detector_L_v2.pth`` and ``dedode_descriptor_B.pth``.
    Environment: EGOMATCH_DEDODE_KEYPOINTS, EGOMATCH_DEDODE_THRESHOLD, EGOMATCH_DEDODE_SHIFT."""

    def __init__(self, weights=None, device="cpu", num_keypoints=None, shift=None):
        import torch
        self.torch, self.device = torch, device
        if device == "cpu":
            if torch.cuda.is_available():
                raise RuntimeError("DeDoDe's keypoint sampler is bound to the GPU it sees at import time: run the CPU path with CUDA_VISIBLE_DEVICES=''")
            torch.set_num_threads(int(os.environ.get("EGOMATCH_CPU_THREADS", "8")))
        self.num_keypoints = int(num_keypoints or os.environ.get("EGOMATCH_DEDODE_KEYPOINTS", 10000))
        self.shift = float(os.environ.get("EGOMATCH_DEDODE_SHIFT", 0.5) if shift is None else shift)
        self.threshold = float(os.environ.get("EGOMATCH_DEDODE_THRESHOLD", 0.1))
        from DeDoDe import dedode_descriptor_B, dedode_detector_L
        from DeDoDe.matchers.dual_softmax_matcher import DualSoftMaxMatcher
        w = weights or os.path.join(os.environ["EGOMATCH_WEIGHTS"], "dedode")
        load = lambda name: torch.load(os.path.join(w, name), map_location="cpu", weights_only=True)  # noqa: E731  (plain state dicts)
        self.detector = dedode_detector_L(device=device, weights=load("dedode_detector_L_v2.pth")).eval()
        self.descriptor = dedode_descriptor_B(device=device, weights=load("dedode_descriptor_B.pth")).eval()
        self.matcher = DualSoftMaxMatcher()

    def match(self, img0, img1, paths=None):
        torch = self.torch
        sync = torch.cuda.synchronize if self.device != "cpu" else (lambda: None)
        sync()
        start = time.perf_counter()
        b0, b1 = Steerers._batch(self, img0), Steerers._batch(self, img1)
        d0 = self.detector.detect(b0, num_keypoints=self.num_keypoints)
        d1 = self.detector.detect(b1, num_keypoints=self.num_keypoints)
        e0 = self.descriptor.describe_keypoints(b0, d0["keypoints"])["descriptions"]
        e1 = self.descriptor.describe_keypoints(b1, d1["keypoints"])["descriptions"]
        m0, m1, _ = self.matcher.match(d0["keypoints"], e0, d1["keypoints"], e1, normalize=True, inv_temp=20, threshold=self.threshold)
        h0, w0 = img0.shape[:2]
        h1, w1 = img1.shape[:2]
        m0, m1 = self.matcher.to_pixel_coords(m0, m1, h0, w0, h1, w1)
        sync()
        ms = 1000.0 * (time.perf_counter() - start)
        return ((m0 - self.shift).cpu().numpy().astype(np.float32), (m1 - self.shift).cpu().numpy().astype(np.float32), ms)


class RIFT:
    """RIFT2 ("RIFT2: Speeding-up RIFT with A New Rotation-Invariance Technique", Li, Xu, Hu and Zhang, 2023; RIFT itself:
    "RIFT: Multi-Modal Image Matching Based on Radiation-Variation Insensitive Feature Transform", IEEE TIP 2020): the
    handcrafted rotation-invariant descriptor with the parameters of the authors' demo: phase congruency over 4 scales and
    6 orientations, FAST on the phase-congruency map, the 5 000 strongest keypoints, main orientations on a patch of 96 px,
    a descriptor of 6 x 6 cells x 6 orientation bins.  The steps follow the authors' MATLAB code (github
    LJY-RS/RIFT2-multimodal-matching-rotation); the phase congruency is that of the Python port (github
    canyagmur/RIFT2-multimodal-matching-rotation-python under $EGOMATCH_REPOS/rift2), the rest is the vectorised port of
    tools/rift_fast.py (the Python port loops over the keypoints and needs about 20 s per 840 x 840 image).  Matching as
    in the demo (matchFeatures with MaxRatio 1: mutual nearest neighbours under the squared distance, no ratio test); the
    geometric filter of the demo is left to the pose estimator of the benchmark, as for every other method.
    ``device="cuda"`` puts the orientation and descriptor step on the GPU (the phase congruency stays on the CPU).
    Environment: EGOMATCH_RIFT_KEYPOINTS (default 5000), EGOMATCH_RIFT_RATIO (default 1 = none)."""

    def __init__(self, weights=None, device="cpu", **_):
        import torch
        self.device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        torch.set_num_threads(int(os.environ.get("EGOMATCH_CPU_THREADS", "4")))
        root = os.path.join(os.environ.get("EGOMATCH_REPOS", "/data/egomatch_work/repos"), "rift2")
        if root not in sys.path:
            sys.path.append(root)                                     # the phase congruency imports ``src.phase_congruency``
        from rift_fast import RIFT2 as Port
        self.port = Port(self.device, npt=int(os.environ.get("EGOMATCH_RIFT_KEYPOINTS", 5000)))
        self.ratio = float(os.environ.get("EGOMATCH_RIFT_RATIO", 1.0))

    def match(self, img0, img1, paths=None):
        start = time.perf_counter()
        gray = [cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img for img in (img0, img1)]
        (k0, d0), (k1, d1) = (self.port.run(g) for g in gray)
        if len(d0) == 0 or len(d1) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), 1000.0 * (time.perf_counter() - start)
        if self.ratio >= 1.0:
            matches = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(d0, d1)
        else:                                                         # the Python port's demo: one direction, ratio test
            matches = [m for m, n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0, d1, k=2) if m.distance < self.ratio * n.distance]
        idx0, idx1 = [m.queryIdx for m in matches], [m.trainIdx for m in matches]
        return k0[idx0].reshape(-1, 2), k1[idx1].reshape(-1, 2), 1000.0 * (time.perf_counter() - start)


class MatchAnything:
    """MatchAnything ("MatchAnything: Universal Cross-Modality Image Matching with Large-Scale Pre-Training", He et al.,
    TPAMI 2026): ELoFTR with the universal feature extractor, released as zju-community/matchanything_eloftr in the Hugging
    Face transformers format (architecture EfficientLoFTRForKeypointMatching), run through the transformers model and image
    processor as the model card shows: both images are resized to 832 x 832 and turned grayscale by the processor; the
    matches of the coarse level (threshold 0.2) are refined and mapped back to the pixels of the original images
    (``post_process_keypoint_matching``).  ``weights`` is the directory of config.json, model.safetensors and
    preprocessor_config.json; the environment needs transformers >= 4.56 (the model card asks for a commit whose fix is
    in every later release)."""

    def __init__(self, weights=None, device="cuda", **_):
        import torch
        from transformers import AutoImageProcessor, AutoModelForKeypointMatching
        self.torch, self.device = torch, device
        if device == "cpu":
            torch.set_num_threads(int(os.environ.get("EGOMATCH_CPU_THREADS", "8")))
        folder = weights or os.path.join(os.environ["EGOMATCH_WEIGHTS"], "matchanything")
        self.processor = AutoImageProcessor.from_pretrained(folder)
        self.model = AutoModelForKeypointMatching.from_pretrained(folder).eval().to(device)

    def match(self, img0, img1, paths=None):
        torch = self.torch
        from PIL import Image
        images = [Image.fromarray(np.ascontiguousarray(img)) for img in (img0, img1)]
        inputs = self.processor(images, return_tensors="pt").to(self.device)
        sync = torch.cuda.synchronize if self.device != "cpu" else (lambda: None)
        sync()
        start = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(**inputs)
        sync()
        ms = 1000.0 * (time.perf_counter() - start)
        sizes = [[(im.height, im.width) for im in images]]
        results = self.processor.post_process_keypoint_matching(outputs, sizes, threshold=0.2)
        k0, k1 = (np.asarray(x.detach().cpu().numpy(), np.float32).reshape(-1, 2) for x in (results[0]["keypoints0"], results[0]["keypoints1"]))
        return k0, k1, ms


METHODS = {"mast3r": Mast3R, "dune_mast3r": Mast3R, "romav2": RoMaV2, "omniglue": OmniGlue, "steerers": Steerers,
           "affsteer": AffSteerers, "affsteer_b": AffSteerers, "loma": LoMa, "loma_r": LoMa, "vggt": VGGT,
           "dedode": DeDoDeV2, "rift": RIFT, "matchanything": MatchAnything}
VARIANTS = {"mast3r": "mast3r", "dune_mast3r": "dune", "loma": "b", "loma_r": "r",        # methods that take ``variant``
            "affsteer": "equi_G", "affsteer_b": "equi_B"}


def to_pair(g, hw_pair):
    """Geometry at the resolution of the model (``depth`` (h, w), ``conf``, ``K0`` / ``K1`` of the models that estimate
    their intrinsics; pixel centres at integer coordinates) in the pixels of the pair: depth and confidence resampled
    (nearest), the intrinsics scaled."""
    H, W = hw_pair
    h, w = g["depth"].shape
    out = {k: v for k, v in g.items() if k not in ("depth", "conf", "K0", "K1")}
    out["depth"] = cv2.resize(np.asarray(g["depth"], np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    out["conf"] = cv2.resize(np.asarray(g["conf"], np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    for i in (0, 1):
        if f"K{i}" in g:
            K = np.array(g[f"K{i}"], np.float64)
            K[0, 0] *= W / w
            K[1, 1] *= H / h
            K[0, 2] = (K[0, 2] + 0.5) * (W / w) - 0.5
            K[1, 2] = (K[1, 2] + 0.5) * (H / h) - 0.5
            out[f"K{i}"] = K
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", required=True, help="directory written by tools/bench_export.py")
    p.add_argument("--method", required=True, choices=sorted(METHODS))
    p.add_argument("--name", default=None, help="method name for the records (default: --method)")
    p.add_argument("--weights", default=None)
    p.add_argument("--device", default=None, help="device of the methods that take one (default: theirs)")
    p.add_argument("--out", required=True)
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--only-roll", type=float, default=None)
    p.add_argument("--geometry", action="store_true",
                   help="also store the relative pose, depth and confidence the model predicts (methods with geometry(): "
                        "mast3r, dune_mast3r, vggt) under <dump>/geometry/<name>/<roll>/<index>.npz for tools/run_bench.py --prior")
    args = p.parse_args()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)          # kill -USR1 <pid>: the stack of every thread, in the log
    cv2.setNumThreads(4)
    cap = float(os.environ.get("EGOMATCH_CUDA_CAP_GB", 0) or 0)                 # next to a training run: this process only
    if cap > 0:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(cap / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    import torch  # noqa: F401  (every method needs it; no_hanging_downloads patches its hub)
    no_hanging_downloads()
    dump = Path(args.dump)
    pairs = [json.loads(l) for l in open(dump / "pairs.jsonl")]
    if args.only_roll is not None:
        pairs = [l for l in pairs if float(l["roll"]) == args.only_roll]
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    done = set()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():                                             # resumable
        for line in open(out):
            try:
                r = json.loads(line)
                done.add((float(r["roll"]), int(r["index"])))
            except json.JSONDecodeError:
                pass
    print(f"loading {args.method} ...", flush=True)
    extra = {"device": args.device} if args.device else {}
    engine = METHODS[args.method](args.weights, variant=VARIANTS[args.method], **extra) if args.method in VARIANTS \
        else METHODS[args.method](args.weights, **extra)
    if args.geometry and hasattr(engine, "geometry") and hasattr(engine, "keep_geometry"):
        engine.keep_geometry = True
    with open(out, "a") as sink:
        for n, meta in enumerate(pairs):
            if (float(meta["roll"]), int(meta["index"])) in done:
                continue
            img0 = cv2.cvtColor(cv2.imread(str(dump / meta["image0"])), cv2.COLOR_BGR2RGB)
            img1 = cv2.cvtColor(cv2.imread(str(dump / meta["image1"])), cv2.COLOR_BGR2RGB)
            rec = {"roll": meta["roll"], "index": meta["index"], "pair": meta["name"], "method": args.name or args.method, "arm": "raw",
                   "groups": meta.get("groups", [])}
            try:
                k0, k1, ms = engine.match(img0, img1, paths=(dump / meta["image0"], dump / meta["image1"]))
                rec.update({"kpts0": np.round(k0, 2).tolist(), "kpts1": np.round(k1, 2).tolist(), "ms": float(ms)})
                if args.geometry and hasattr(engine, "geometry"):
                    start = time.perf_counter()
                    g = to_pair(engine.geometry(), img0.shape[:2])
                    folder = dump / "geometry" / (args.name or args.method) / f"{float(meta['roll']):g}"
                    folder.mkdir(parents=True, exist_ok=True)
                    arrays = {"R": np.asarray(g["R"], np.float32), "t": np.asarray(g["t"], np.float32),
                              "depth": g["depth"].astype(np.float16), "conf": g["conf"].astype(np.float16)}
                    arrays.update({k: np.asarray(g[k], np.float32) for k in ("K0", "K1") if k in g})   # the model's intrinsics, if it estimates them
                    np.savez_compressed(folder / f"{meta['index']}.npz", **arrays)
                    rec["geom_ms"] = 1000.0 * (time.perf_counter() - start)
            except Exception as error:  # noqa: BLE001
                import traceback
                rec["error"] = f"{type(error).__name__}: {error}"[:300]
                traceback.print_exc()
            sink.write(json.dumps(rec) + "\n")
            sink.flush()
            if (n + 1) % 20 == 0 or n == len(pairs) - 1:
                print(f"{n + 1}/{len(pairs)} pairs", flush=True)
    print("wrote", out)
    total = errors = empty = 0                                             # a run that wrote no matches must be seen (2026-12-06: VGGT's
    for line in open(out):                                                 # visibility was thresholded at 20 instead of 0.2)
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        total += 1
        errors += "error" in r
        empty += "error" not in r and not r.get("kpts0")
    print(f"summary: {total} records in {out.name}, {errors} errors, {empty} without matches", flush=True)
    if str(getattr(engine, "device", "")) != "cpu":                                 # the light lane bounds this number
        try:
            if torch.cuda.is_available():
                print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        except Exception:  # noqa: BLE001 -- a report, not a result
            pass


if __name__ == "__main__":
    main()
