# EgoMatch

**EgoMatch: Decoupling Camera Ego-Motion for Generalizable Feature Extraction and Matching**
Ranyang Li, Nan Wei, Zhipeng Lin, Wufeng Liu, Chao Fan, Junjun Pan. Submitted to *IEEE Transactions on Image Processing*.

Learned matchers learn camera motion and scene motion jointly from mostly upright images, so an in-plane
camera roll can make them fail completely. EgoMatch estimates the camera ego-motion of an image pair once and
hands it to a **frozen** extractor/matcher as a constraint on where to search. No matcher weight is changed.

The decoupler, **EpiHDec**, predicts the relative roll, the two-view epipolar geometry, and a per-pixel search
distribution along epipolar lines in one forward pass, without depth supervision:
grid-aligned DINOv2 + CNN features, 2-D rotary cross-view attention with a geometry token, closed-form
homography and multi-seed essential-matrix solvers with analytical Jacobians and pose covariance, and a
17-hypothesis sweep along each epipolar ray. Three training-free interfaces pass the prediction to a matcher:
canonical de-rolling, an anisotropic epipolar bias on attention logits, and two-hypothesis RANSAC-inlier
arbitration (`Sel`).

| | |
|---|---|
| Paper (submitted version) | [`paper/EgoMatch_TIP_manuscript.pdf`](paper/EgoMatch_TIP_manuscript.pdf) |
| Supplementary material | [`paper/EgoMatch_TIP_supplement.pdf`](paper/EgoMatch_TIP_supplement.pdf) |
| Checkpoints | [Release v1.0](https://github.com/liranyang123456-commits/EgoMatch/releases) (`epihdec_x_step40000.pt`, `epihdec_l_step40000.pt`) |
| Per-pair results behind every table | [`paper_results/`](paper_results) |

## Main result: roll robustness on identical pairs

Pose AUC@5 (%) averaged over rolls of 30°–180° of image B (HPatches: Correct@3). Every method is scored on the
same pairs of each benchmark. Average rank is taken over the methods evaluated on all six domains.

| Method | Retrained for rotation | MegaDepth-1500 | ScanNet-1500 | TUM RGB-D | 7-Scenes | Endoscopy | HPatches | Avg. rank |
|---|:-:|---:|---:|---:|---:|---:|---:|---:|
| RoMa (frozen) | – | 33.9 | 14.4 | 21.7 | 9.0 | 23.9 | 60.7 | 10.8 |
| Steerers | yes | 61.3 | 16.7 | 35.6 | 12.9 | 32.5 | 96.6 | 7.3 |
| LoMa-R | yes | 66.6 | 28.6 | 36.3 | 15.4 | 37.7 | 96.6 | 4.2 |
| RoMa v2 | yes | 64.1 | **30.4** | **39.1** | **17.5** | 43.9 | **100.0** | 2.7 |
| RoMa + VGGT roll prior | – | 59.3 | 26.5 | – | 15.9 | 41.3 | – | – |
| ELoFTR + EpiHDec-X (ours) | – | 65.0 | 15.3 | 36.8 | 14.3 | 49.2 | 74.5 | 6.3 |
| RoMa + EpiHDec-X (ours) | – | **70.8** | 25.8 | 38.3 | 15.1 | 55.3 | 89.7 | 3.7 |
| ELoFTR + EpiHDec-X + Sel (ours) | – | 64.9 | 18.2 | 37.2 | **17.5** | 49.9 | **100.0** | 3.8 |
| RoMa + EpiHDec-X + Sel (ours) | – | 70.4 | 26.9 | 38.1 | 16.3 | **55.9** | 99.3 | **2.5** |

On MegaDepth-1500 and simulated endoscopy, frozen RoMa with EpiHDec-X is significantly better than the best
retrained competitor (+4.2 points vs. LoMa-R, 95% CI [1.9, 6.5]; +11.4 vs. RoMa v2, CI [8.5, 14.6]). It is
within one point of RoMa v2 on TUM RGB-D, and it is 4.6 points below RoMa v2 on ScanNet-1500, where wide-baseline
indoor roll estimation is still the main limitation. Full per-roll tables and all paired tests are in the
supplementary material.

Notes for a fair reading: our MegaDepth training index covers scenes 0015 and 0022, which are also the scenes of
MegaDepth-1500 (7 of the 1,500 test pairs, but nearly all test images, occur in training pairs), so MegaDepth-1500
is an in-domain result for the decoupler. The four YFCC100M test scenes show landmarks absent from our training
scenes (0015 is St. Peter's Square, 0022 the Brandenburg Gate); on them (3,750 pairs), frozen SP+LG / ELoFTR / RoMa
with EpiHDec-X reach 65.9 / 73.2 / 76.2 at 60° roll against exact-roll oracles of 66.5 / 74.3 / 76.4. EpiHDec-X also
plugs into RoMa v2: on the pairs of the table above it raises its rolled mean by 8.5 points on MegaDepth-1500,
11.8 on endoscopy, and 1.8 on ScanNet-1500 (supplement, Section S8). Each model was trained once (single seed); a
retraining on 140 MegaDepth scenes disjoint from every test set and a second seed are in progress
(`paper/tools/server/`).

## Repository layout

```text
egomatch/        python package: geometry, decoupler (EpiHDec), losses, conditioning interfaces,
                 bench (pairs, metrics, matcher wrappers, arms), data loaders, synthetic data, unit tests
tools/           run_bench.py (all benchmarks and arms), external_match.py (external matchers),
                 traj_bench.py (trajectory chaining), qualitative_roll.py, latency tools
train/           train_decoupler.py
probes/          diagnostic probes of the pilot study
cloud/           the reproduction pipeline used on one A100: bootstrap, data download, weights,
                 job queue and every job script
docs/            design notes
paper/           LaTeX source of the manuscript and supplement, figures, and paper/tools/: the scripts
                 that regenerate every table, figure and statistic from the per-pair records
paper_results/   egomatch_paper_metrics.json (aggregated metrics), sota_final.json / forest.json /
                 avg_rank.json (identical-pair comparison and bootstrap tests), per_pair/*.csv.gz
                 (per-pair pose errors, MMA, corner errors and roll estimates of every run used in the paper)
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
(scenes 0015/0022), 14 handheld TUM RGB-D sequences, and the simulated endoscopy set EgoDeform.
EpiHDec-L: 14,500 + 20,000 updates with the local read-out. ScanNet is never used for training.

## Reproducing the paper's tables and figures

```bash
cd paper/tools
python sota_final.py     # identical-pair comparison and paired statistics -> sota_final.json
python make_tables.py    # Tables III and IV
python make_tables2.py   # Tables V-VIII
python build_figs_v4.py  # Figs. 1, 3, 4
python make_supp.py      # supplementary tables
```

The scripts read the server result snapshot (`summary.json` / `records.jsonl` per run); adapt the paths at the top
of `recs.py`. The per-pair CSV files in `paper_results/per_pair/` contain the same records in compact form.

## Datasets (not included)

`cloud/01_download_data.sh` prepares the public data: MegaDepth, ScanNet-1500 (test split; terms of use apply),
TUM RGB-D, 7-Scenes, HPatches, YFCC100M, KITTI odometry, and Bonn RGB-D Dynamic. SCARED and StereoMIS must be
obtained under their own licenses. The simulated endoscopy set EgoDeform is rendered with the EgoDeform-Sim generator
(https://github.com/liranyang123456-commits/EgoRecon-XL) on C3VDv2 colon meshes; see Section S6 of the supplement.

## License

MIT (see `LICENSE`). Third-party matchers keep their own licenses.
