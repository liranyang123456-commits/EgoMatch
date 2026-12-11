#!/usr/bin/env bash
# Stage S1: train EpiHDec on the A100 80 GB -- single stage, highest resolution, VRAM filled automatically.
#
#   * Resolution: ONE stage at HEIGHT x WIDTH (default 512x640), no low-resolution pre-training stage: the trainable
#     network (local stem + RoPE matcher + sweep head = 8.1M parameters, plus the last ViT blocks: 22.4M trainable
#     with ViT-B) does not need a curriculum; scale and roll variety come from the augmentation of the data pipeline.
#   * Batch: tools/find_max_batch.py measures the largest batch that fits 90 % of the GPU, capped at MAX_BATCH (128).
#     Measured on the desktop GPU (FP32, RTX 2080 Ti): 0.83 GiB per training pair with ViT-S and 0.99 GiB with ViT-B
#     at 512x640, so an A100 80GB in bf16 should take roughly 110-140 pairs per step (S0 measures it).
#     If the cap is reached with VRAM to spare the script says so -- raise HEIGHT/WIDTH (640x832) rather than the batch.
#   * Data budget: TOTAL_PAIRS pairs are seen in total (default 6.4M = 64 pairs x 100k passes), so a larger batch
#     means fewer, bigger passes and the wall-clock stays about constant.  STEPS overrides the automatic count
#     (a "pass" = one forward/backward of BATCH pairs).
#   * accum reaches TARGET_EFF_BATCH pairs per optimizer update when the batch is smaller.  WARMUP / TEACHER /
#     VAL_EVERY / CKPT_EVERY are counted in optimizer updates and scaled by accum for the training script.
#   * Precision: bf16 where the GPU supports it (A100), fp32 otherwise.
#   * Held-out sources (MegaDepth-1500 / ScanNet-1500) only monitor the training curves: never select a checkpoint on
#     them, they are the test benchmarks of the paper.
#   * Auto-resume: the newest checkpoint of RUN_NAME is continued.
#
# Usage:
#   bash cloud/11_train_decoupler.sh /data/egomatch_work
#   HEIGHT=640 WIDTH=832 bash cloud/11_train_decoupler.sh /data/egomatch_work          # more resolution, fewer pairs
#   STEPS=8 HEIGHT=256 WIDTH=320 MAX_BATCH=2 WORKERS=0 ARCH=dinov2_s RUN_NAME=dryrun bash cloud/11_train_decoupler.sh J:/ego_feature_matching
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EGOMATCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE="${1:-$HOME/egomatch_work}"
DATA_ROOT="${DATA_ROOT:-${WORKSPACE}/datasets}"
RUN_NAME="${RUN_NAME:-s1_epihdec_512x640}"
OUT_DIR="${OUT_DIR:-${WORKSPACE}/runs/${RUN_NAME}}"
mkdir -p "${OUT_DIR}"
source "${SCRIPT_DIR}/common.sh"
egomatch_activate "${WORKSPACE}"
AMP="$(egomatch_amp)"

HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-640}"
ARCH="${ARCH:-dinov2_b}"
WEIGHTS="${EGOMATCH_WEIGHTS_DIR:-${WORKSPACE}/weights/dinov2_vitb14}"
TOTAL_PAIRS="${TOTAL_PAIRS:-6400000}"
STEPS="${STEPS:-}"
TARGET_EFF_BATCH="${TARGET_EFF_BATCH:-128}"
MAX_BATCH="${MAX_BATCH:-128}"
PROBE_STEPS="${PROBE_STEPS:-4}"
WORKERS="${WORKERS:-8}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"       # the loader queue lives in shared memory: WORKERS x PREFETCH_FACTOR x ~1.4 GB
#                                          (the cloud container is limited to 125 GiB of RAM for everything that runs in it)
VAL_BATCHES="${VAL_BATCHES:-32}"         # val batches x batch pairs per validation; the loader runs in the main process
KEEP_EVERY="${KEEP_EVERY:-0}"            # keep every N-th checkpoint besides the last three (0 = off; in passes)
WARMUP="${WARMUP:-2000}"                  # optimizer updates
TEACHER="${TEACHER:-3000}"                # optimizer updates with ground-truth targets in the geometry solvers
VAL_EVERY="${VAL_EVERY:-2000}"            # optimizer updates
CKPT_EVERY="${CKPT_EVERY:-2000}"          # optimizer updates
LR="${LR:-2e-4}"
UNFREEZE="${UNFREEZE:-2}"
ROLL_PROB="${ROLL_PROB:-0.5}"            # probability of a large camera roll per training image
RAY_BINS="${RAY_BINS:-16}"               # parallax hypotheses per epipolar ray
HEADROOM="${HEADROOM:-0.10}"             # fraction of the whole GPU the batch search leaves to other jobs (raise it when
                                         # the light lane keeps running next to a heavier model, e.g. ViT-L)
export EGOMATCH_WEIGHTS_DIR="${WEIGHTS}"

BATCH_YAML="${OUT_DIR}/batch_${HEIGHT}x${WIDTH}_${ARCH}.yaml"
if [[ ! -f "${BATCH_YAML}" ]]; then
    echo "=== [1/3] filling the GPU: largest training batch at ${HEIGHT}x${WIDTH} (${AMP}) ==="
    python "${EGOMATCH_DIR}/tools/find_max_batch.py" --height "${HEIGHT}" --width "${WIDTH}" --arch "${ARCH}" \
        --amp "${AMP}" --headroom "${HEADROOM}" --max-batch "${MAX_BATCH}" --steps "${PROBE_STEPS}" --out "${BATCH_YAML}"
fi
BATCH="$(awk '/^batch_fastest:/ {print $2}' "${BATCH_YAML}")"
LARGEST="$(awk '/^batch:/ {print $2}' "${BATCH_YAML}")"
PEAK="$(awk '/^peak_gib:/ {print $2}' "${BATCH_YAML}")"
if [[ -z "${BATCH}" || "${BATCH}" -lt 1 ]]; then
    echo "ERROR: could not read the batch size from ${BATCH_YAML}" >&2
    exit 1
fi
if [[ "${LARGEST}" -ge "${MAX_BATCH}" ]]; then
    echo "--- the batch cap (${MAX_BATCH}) was reached with ${PEAK} GiB in use: raise HEIGHT/WIDTH to use the rest of the GPU ---"
fi
ACCUM=$(( (TARGET_EFF_BATCH + BATCH - 1) / BATCH ))
if [[ -z "${STEPS}" ]]; then
    STEPS=$(( (TOTAL_PAIRS + BATCH - 1) / BATCH ))                         # constant data budget, whatever the batch
fi
echo "=== [2/3] batch=${BATCH} (largest within budget: ${LARGEST}, ${PEAK} GiB) accum=${ACCUM} -> $(( BATCH * ACCUM )) pairs / update, ${STEPS} passes = $(( BATCH * STEPS )) pairs in $(( (STEPS + ACCUM - 1) / ACCUM )) updates, ${HEIGHT}x${WIDTH}, ${ARCH}, unfreeze=${UNFREEZE}, ${AMP} ==="

# Training sources that exist under DATA_ROOT are used automatically (warnings are printed for the missing ones).
if ! egomatch_sources "${DATA_ROOT}"; then
    echo "ERROR: no training data under ${DATA_ROOT} (run cloud/01_download_data.sh)" >&2
    exit 1
fi
egomatch_eval_specs "${DATA_ROOT}" check
echo "=== [3/3] training: ${EGOMATCH_SPECS[*]} ==="

RESUME_ARGS=()
LATEST_CKPT="$(ls -1 "${OUT_DIR}"/checkpoint_step*.pt 2>/dev/null | sort | tail -n 1 || true)"
[[ -n "${LATEST_CKPT}" ]] && { echo "resuming from ${LATEST_CKPT}"; RESUME_ARGS=(--resume "${LATEST_CKPT}"); }

CMD=(python "${EGOMATCH_DIR}/train/train_decoupler.py"
    --data "${EGOMATCH_SPECS[@]}" --source-weights "${EGOMATCH_WEIGHTS[@]}"
    --height "${HEIGHT}" --width "${WIDTH}"
    --arch "${ARCH}" --weights-dir "${WEIGHTS}" --unfreeze-dino-blocks "${UNFREEZE}"
    --amp "${AMP}" --batch "${BATCH}" --accum "${ACCUM}"
    --lr "${LR}" --dino-lr-scale 0.1 --weight-decay 0.01
    --steps "${STEPS}" --warmup "${WARMUP}" --teacher-steps $(( TEACHER * ACCUM ))
    --roll-prob "${ROLL_PROB}" --ray-bins "${RAY_BINS}" --workers "${WORKERS}" --prefetch-factor "${PREFETCH_FACTOR}"
    --log-every 20 --val-every $(( VAL_EVERY * ACCUM )) --val-batches "${VAL_BATCHES}"     --ckpt-every $(( CKPT_EVERY * ACCUM )) --keep-every "${KEEP_EVERY}"
    --out "${OUT_DIR}")
[[ ${#EGOMATCH_EVAL[@]} -gt 0 ]] && CMD+=(--val-data "${EGOMATCH_EVAL[@]}")
[[ ${#RESUME_ARGS[@]} -gt 0 ]] && CMD+=("${RESUME_ARGS[@]}")
# Recipe switches (cloud/recipe.sh holds the confirmed values; compared by the pilot jobs 170-177r):
# SWEEP_DETACH=none|context|all, FLOW_MODE=soft|argmax, LEARN_SCALE=1, LR_NEW=<lr of the new modules>,
# READOUT=local|self|cross -- where the similarity is read off (RoPECoarseMatcher): local = a convolution head on the
# fused tokens (the recipe: validation coarse accuracy 0.558 against 0.25-0.29 for cross, pilots p21 / p22 of
# 2026-12-06), self = within each image, cross = the first design; a resumed run takes the flag from its checkpoint;
# TOKEN_DETACH, COARSE_COLUMNS, COARSE_MIN_MOTION, STRAIGHT_ROLL_MAX: see cloud/recipe.sh;
# MIN_SCALE=<0..1> -- the camera view augmentation (2026-12-05 21:40): every training image is shrunk and shifted in the
# canvas with exact ground truth.  (The pilots p0-p20, on which the first explanations of the collapse rested, all
# trained with the batch-wide ``has_flow`` bug of ``make_targets``, fixed on 2026-12-06: their MegaDepth / TUM targets
# were the query's own cell.)
EXTRA_ARGS=()
[[ -n "${SWEEP_DETACH:-}" ]] && EXTRA_ARGS+=(--sweep-detach "${SWEEP_DETACH}")
[[ -n "${FLOW_MODE:-}" ]] && EXTRA_ARGS+=(--flow-mode "${FLOW_MODE}")
[[ "${LEARN_SCALE:-0}" != "0" ]] && EXTRA_ARGS+=(--learn-scale)
[[ -n "${LR_NEW:-}" ]] && EXTRA_ARGS+=(--lr-new "${LR_NEW}")
EXTRA_ARGS+=(--readout "${READOUT:-local}")
EXTRA_ARGS+=(--min-scale "${MIN_SCALE:-0.75}")      # camera view augmentation (roll + shrink + shift, exact ground truth)
EXTRA_ARGS+=(--coarse-columns "${COARSE_COLUMNS:-all}")            # cells of A that compete in the column softmax
[[ "${TOKEN_DETACH:-0}" != "0" ]] && EXTRA_ARGS+=(--token-detach)        # the token's heads do not train the encoder
EXTRA_ARGS+=(--coarse-min-motion "${COARSE_MIN_MOTION:-0}")     # cells that stay put get no coarse loss when > 0
[[ -n "${STRAIGHT_ROLL_MAX:-}" ]] && EXTRA_ARGS+=(--straight-roll-max "${STRAIGHT_ROLL_MAX}")      # geometry only on pairs without a large roll
[[ -n "${SCHED_STEPS:-}" ]] && EXTRA_ARGS+=(--sched-steps "${SCHED_STEPS}")      # the cosine schedule of a longer run (pilots)
# S3 (only in the S3 copy of the code, /data/coding/egomatch_s3): FINE_ALONG / FINE_REACH = the second pass of the sweep
# head, SUBCELL = the sub-cell read-out, INIT_FROM = the checkpoint of another run to start from (new heads at their init).
[[ -n "${FINE_ALONG:-}" ]] && EXTRA_ARGS+=(--fine-along "${FINE_ALONG}")
[[ -n "${FINE_REACH:-}" ]] && EXTRA_ARGS+=(--fine-reach "${FINE_REACH}")
[[ -n "${FINE_PRIOR:-}" ]] && EXTRA_ARGS+=(--fine-prior "${FINE_PRIOR}")
[[ -n "${SUBCELL:-}" && "${SUBCELL}" != "0" ]] && EXTRA_ARGS+=(--subcell "${SUBCELL}")
[[ -n "${INIT_FROM:-}" ]] && EXTRA_ARGS+=(--init-from "${INIT_FROM}")
[[ -n "${SEED:-}" ]] && EXTRA_ARGS+=(--seed "${SEED}")      # SEED: the same run with another random seed (20261203 by default)
[[ ${#EXTRA_ARGS[@]} -gt 0 ]] && CMD+=("${EXTRA_ARGS[@]}")
echo "recipe: ${EXTRA_ARGS[*]:-main run (every switch off)}"
if [[ -n "${DRY_RUN:-}" ]]; then                                                 # print the command, start nothing (job templates)
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi
"${CMD[@]}" 2>&1 | tee -a "${OUT_DIR}/train.stdout.log"
