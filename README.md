# EgoMatch

EgoMatch estimates the camera ego-motion of an image pair once and hands it to a **frozen** extractor or matcher
as a constraint on where to search. No matcher weight is changed.

The decoupler, **EpiHDec**, predicts the relative roll, the two-view epipolar geometry, and a per-pixel search
distribution along epipolar lines in one forward pass, without depth supervision: grid-aligned DINOv2 plus a CNN
stem, 2-D rotary cross-view attention with a geometry token, closed-form homography and multi-seed essential-matrix
solvers with analytical Jacobians, and a 17-hypothesis sweep along each epipolar ray. Three training-free
interfaces pass the prediction to a matcher: canonical de-rolling, an anisotropic epipolar bias on attention
logits, and two-hypothesis RANSAC-inlier arbitration (`Sel`).

Checkpoints: [Release v1.0](https://github.com/liranyang123456-commits/EgoMatch/releases)
(`epihdec_x_step40000.pt`, `epihdec_l_step40000.pt`).

## Repository layout

```text
egomatch/   python package: geometry, decoupler (EpiHDec), losses, conditioning interfaces,
            bench (pairs, metrics, matcher wrappers, arms), data loaders, synthetic data, unit tests
tools/      run_bench.py (benchmarks and arms), external_match.py (external matchers),
            traj_bench.py (trajectory chaining), qualitative_roll.py, latency tools
train/      train_decoupler.py
probes/     diagnostic probes
cloud/      reproduction pipeline for one A100: bootstrap, data download, weights, job queue;
            cloud/tip/: scene-disjoint MegaDepth training data and RoMa v2 with EpiHDec-X
docs/       design notes
```

## Installation

Python 3.10, PyTorch >= 2.2 (bf16 on Ampere GPUs), plus numpy, opencv-python, matplotlib, poselib, einops.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install numpy opencv-python matplotlib poselib einops
python egomatch/tests/test_decoupler.py      # unit tests; most need no GPU
```

The DINOv2 ViT-B/14 weights are loaded from `EGOMATCH_WEIGHTS_DIR` (see `cloud/02_weights.sh`).

## Evaluation

```bash
# frozen ELoFTR on MegaDepth-1500 at 0 and 60 degrees roll: plain, SIFT bootstrap, EpiHDec, exact roll
python tools/run_bench.py --bench megadepth1500 --root <data>/megadepth_1500 --step 6 \
    --methods eloftr --arms raw deroll_sift deroll_model deroll_oracle --roll 0 60 \
    --epihdec epihdec_x_step40000.pt --out results/bench/md_eloftr
```

Each run writes `records.jsonl` (one line per pair, method, and arm) and `summary.json`. Poses are estimated
with PoseLib (1 px epipolar / 2 px reprojection threshold); a failed estimate counts as 90 degrees.

## Training

```bash
bash cloud/11_train_decoupler.sh <workspace>     # see cloud/recipe.sh and cloud/jobs/ for the exact schedules
```

EpiHDec-X: 5,000 updates at 2e-4 followed by 20,000 updates at 5e-5 (128 pairs per update) on MegaDepth
(scenes 0015 and 0022), 14 handheld TUM RGB-D sequences, and the simulated endoscopy set EgoDeform.
EpiHDec-L: 14,500 + 20,000 updates with the local read-out. ScanNet is not used for training.

## Datasets

The datasets themselves are not in this repository. `cloud/01_download_data.sh` prepares the public ones:
MegaDepth, ScanNet-1500 (test split; terms of use apply), TUM RGB-D, 7-Scenes, HPatches, YFCC100M,
KITTI odometry, and Bonn RGB-D Dynamic. SCARED and StereoMIS must be obtained under their own licenses.
The simulated endoscopy set EgoDeform is rendered with the EgoDeform-Sim generator
(https://github.com/liranyang123456-commits/EgoRecon-XL) on C3VDv2 colon meshes.

## License

MIT (see `LICENSE`). Third-party matchers keep their own licenses.
