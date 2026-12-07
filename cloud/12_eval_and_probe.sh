#!/usr/bin/env bash
# Stage S2: Go / No-Go gates of the trained EpiHDec before investing in matcher fine-tuning (S3).
#   G1  decoupler latency (batch 1): reported against the target (default 15 ms), not blocking
#   G2  accuracy without teacher forcing on a HELD-OUT source, plain and under random camera roll (blocking):
#         median rotation error < 5 deg, ego-flow EPE < 5 px, roll error under roll < 8 deg
#   G3  zero-retraining conditioning gain of a matcher (paired sign test) is measured by the evaluation scripts of the
#       paper (protocol of scripts/paper_tables.py), not here.
# Usage:
#   bash cloud/12_eval_and_probe.sh /data/egomatch_work runs/s1_epihdec_512x640/checkpoint_step00060000.pt
#   bash cloud/12_eval_and_probe.sh /data/egomatch_work <ckpt> tum:/data/egomatch_work/datasets/tum_rgbd/rgbd_dataset_freiburg3_walking_halfsphere
#   HEIGHT=256 WIDTH=320 BATCHES=2 bash cloud/12_eval_and_probe.sh J:/ego_feature_matching <ckpt> tum:J:/.../rgbd_dataset_freiburg1_desk
# Without data specs the held-out TUM sequence freiburg2_desk is used (never a training source of 11_train_decoupler.sh).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EGOMATCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE="${1:?workspace (holds .venv and datasets)}"
CKPT="${2:?path to a trained EpiHDec checkpoint}"
shift 2
if [[ $# -eq 0 ]]; then
    HELD_OUT="${HELD_OUT:-${WORKSPACE}/datasets/tum_rgbd/rgbd_dataset_freiburg2_desk}"
    [[ -d "${HELD_OUT}" ]] || { echo "ERROR: held-out sequence ${HELD_OUT} not found (STAGES=tum bash cloud/01_download_data.sh) or pass data specs" >&2; exit 1; }
    set -- "tum:${HELD_OUT}"
fi
source "${SCRIPT_DIR}/common.sh"
egomatch_activate "${WORKSPACE}"

python "${EGOMATCH_DIR}/tools/eval_decoupler.py" --ckpt "${CKPT}" --data "$@" \
    --height "${HEIGHT:-512}" --width "${WIDTH:-640}" --batches "${BATCHES:-8}" --batch "${BATCH:-8}" \
    --workers "${WORKERS:-4}" --amp auto --latency-target "${LATENCY_TARGET:-15}"
