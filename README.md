# EgoMatch: Decoupling Camera Ego-Motion for Generalizable Feature Extraction and Matching

EgoMatch decouples global camera ego-motion once per image pair and supplies it to **frozen** feature extractors and matchers as an explicit search constraint without modifying any matcher weights.

Our lightweight depth-free decoupler, **EpiHDec**, estimates relative in-plane roll, two-view epipolar geometry, and per-cell ray search distributions in a single forward pass (~96 ms in `bf16` on an A100 GPU) by combining a grid-aligned DINOv2 + residual CNN encoder, 2-D rotary cross-view attention with a global geometry token, closed-form homography and 105-seed essential-matrix solvers with analytical Jacobians and $5\times 5$ pose covariance, and a 17-hypothesis 1-D parallax sweep along epipolar rays. Three training-free interfaces condition arbitrary frozen matchers:

1. **Principal-point canonical de-rolling** (with optional $|\hat{\theta}| \ge T$ threshold gating)
2. **Uncertainty-gated anisotropic epipolar–parallax attention-logit bias** (with per-match static-rigidity weights)
3. **Two-hypothesis RANSAC-inlier arbitration (`Sel`)**

Pretrained checkpoints are in the [v1.0 release](https://github.com/liranyang123456-commits/EgoMatch/releases/tag/v1.0): `epihdec_x_step40000.pt` (EpiHDec-X, used for all main results) and `epihdec_l_step40000.pt` (EpiHDec-L), with `SHA256SUMS.txt`. The scene-disjoint and second-seed EpiHDec-X checkpoints reported in the supplementary material are not part of this release; they can be retrained with the same two-stage recipe, on the 140 scene-disjoint MegaDepth scenes prepared by `cloud/tip/mdclean_prepare.sh` or with `--seed 20261204` in `train/train_decoupler.py`.

## Repository Layout

```text
egomatch/   core package: two-view geometry, EpiHDec decoupler, losses, conditioning interfaces,
            benchmarking harness (dataset loaders, PoseLib metrics, matcher wrappers), unit tests
tools/      run_bench.py (unified identical-pair benchmark runner), external_match.py (external SOTA matchers),
            traj_bench.py (chained camera trajectories), roll_search.py, finetune_eloftr.py, dataset audit tools
train/      train_decoupler.py (two-stage depth-free training)
probes/     controlled ground-truth ego-motion diagnostic probes (Section III)
cloud/      end-to-end single-A100 reproduction scripts, dataset preparation, and job definitions;
            cloud/tip/: 140-scene disjoint MegaDepth training and RoMa v2 + EpiHDec-X evaluation
```

## Installation

Requires Python >= 3.10 and PyTorch >= 2.2 (`bf16` recommended on Ampere+ GPUs), together with `numpy`, `opencv-python`, `matplotlib`, `poselib`, and `einops`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install numpy opencv-python matplotlib poselib einops

# Run unit tests (CPU-compatible)
python egomatch/tests/test_decoupler.py
python egomatch/tests/test_geometry.py
python egomatch/tests/test_conditioning.py
python egomatch/tests/test_bench.py
```

DINOv2 ViT-B/14 weights are loaded from `EGOMATCH_WEIGHTS_DIR` (see `cloud/02_weights.sh`).

## Identical-Pair Evaluation

```bash
# Evaluate frozen EfficientLoFTR on MegaDepth-1500 at 0 and 60 degrees roll:
# plain matcher, SIFT homography bootstrap, EpiHDec-X de-rolling, and exact-roll oracle
python tools/run_bench.py --bench megadepth1500 --root <data>/megadepth_1500 --step 6 \
    --methods eloftr --arms raw deroll_sift deroll_model deroll_oracle --roll 0 60 \
    --epihdec epihdec_x_step40000.pt --out results/bench/md_eloftr
```

Every run produces per-pair logs in `records.jsonl` and aggregated metrics in `summary.json`. Relative poses are estimated via PoseLib essential-matrix RANSAC (1-px epipolar, 2-px reprojection threshold, failed estimates scored at 90 degrees); planar HPatches pairs are scored by MAGSAC homography corner transfer error (`Correct@3`).

## Two-Stage Training

```bash
bash cloud/11_train_decoupler.sh <workspace>     # see cloud/recipe.sh and cloud/jobs/ for full schedules
```

- **EpiHDec-X**: 5,000 Stage-1 updates at `2e-4` + 20,000 Stage-2 updates at `5e-5` (effective batch size 128 pairs/update) on MegaDepth (scenes `0015`/`0022`, or 140 disjoint scenes in `cloud/tip/`), 14 handheld TUM RGB-D sequences, and 171 simulated endoscopy scenes from EgoDeform.
- **EpiHDec-L**: 14,500 Stage-1 + 20,000 Stage-2 updates with pre-attention local descriptor readout.

## Benchmarks (12 Suites)

Public benchmark preparation is automated in `cloud/01_download_data.sh`: MegaDepth-1500, ScanNet-1500 (official Terms of Use apply), TUM RGB-D (pairwise and 12,159 chained trajectory links), 7-Scenes, HPatches, YFCC100M (4 unseen landmarks), KITTI Odometry, Bonn RGB-D Dynamic, and MPI-Sintel. Clinical endoscopy benchmarks (SCARED, StereoMIS) follow their respective dataset licenses, and simulated deforming endoscopy (EgoDeform) is rendered on C3VDv2 colon meshes via [EgoDeform-Sim](https://github.com/liranyang123456-commits/EgoRecon-XL).

## License

Released under the MIT License (see `LICENSE`). Third-party baseline matchers retain their original licenses.
