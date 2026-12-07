#!/usr/bin/env bash
# Stage S0: calibrate the machine for EpiHDec before the long run.  Safe on any GPU (fp32 where bf16 is missing).
#   S0-0  data audit (model free): every training / held-out source under WORKSPACE/datasets is read and its ground
#         truth is checked photometrically -- run this before trusting any reader on real data
#   S0-1  largest training batch that fills the GPU (precision = bf16 when available), at the training resolution
#         and two reference resolutions
#   S0-2  EpiHDec inference latency (decoupler only, batch 1)
#   S0-3  training-free roll anchor: pure rotation against real parallax
# Usage:
#   bash cloud/10_s0_analysis.sh /data/egomatch_work
#   RESOLUTIONS="256 320" MAX_BATCH=4 PAIRS=4 bash cloud/10_s0_analysis.sh J:/ego_feature_matching     # local dry run
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EGOMATCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE="${1:-$HOME/egomatch_work}"
DATA_ROOT="${DATA_ROOT:-${WORKSPACE}/datasets}"
OUT_DIR="${OUT_DIR:-${WORKSPACE}/runs/s0}"
ARCH="${ARCH:-dinov2_b}"
WEIGHTS="${EGOMATCH_WEIGHTS_DIR:-${WORKSPACE}/weights/dinov2_vitb14}"
RESOLUTIONS="${RESOLUTIONS:-512 640 384 512 640 832}"
MAX_BATCH="${MAX_BATCH:-256}"
PROBE_STEPS="${PROBE_STEPS:-4}"
PAIRS="${PAIRS:-8}"
export EGOMATCH_WEIGHTS_DIR="${WEIGHTS}"
mkdir -p "${OUT_DIR}"
source "${SCRIPT_DIR}/common.sh"
egomatch_activate "${WORKSPACE}"
AMP="$(egomatch_amp)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader) | precision ${AMP} | arch ${ARCH}"

echo "=== [S0-0] data audit (model free): ground-truth warp must beat the unwarped image and the inverse pose ==="
if egomatch_sources "${DATA_ROOT}"; then
    python "${EGOMATCH_DIR}/tools/audit_data.py" --data "${EGOMATCH_SPECS[@]}" --pairs "${PAIRS}" \
        --height 512 --width 640 --out "${OUT_DIR}/data_audit_train.json"
else
    echo "  no training source under ${DATA_ROOT} yet (see cloud/01_download_data.sh)"
fi
egomatch_eval_specs "${DATA_ROOT}"
if [[ ${#EGOMATCH_EVAL[@]} -gt 0 ]]; then
    python "${EGOMATCH_DIR}/tools/audit_data.py" --data "${EGOMATCH_EVAL[@]}" --pairs "${PAIRS}" \
        --height 512 --width 640 --out "${OUT_DIR}/data_audit_eval.json"
fi

echo "=== [S0-1] largest training batch (headroom 10%); the first resolution is the training one ==="
set -- ${RESOLUTIONS}
while [[ $# -ge 2 ]]; do
    python "${EGOMATCH_DIR}/tools/find_max_batch.py" --height "$1" --width "$2" --arch "${ARCH}" --amp "${AMP}" \
        --headroom 0.10 --max-batch "${MAX_BATCH}" --steps "${PROBE_STEPS}" --out "${OUT_DIR}/batch_$1x$2.yaml"
    shift 2
done

echo "=== [S0-2] EpiHDec inference latency (batch 1, 512x640; random weights are enough for timing) ==="
python - "${EGOMATCH_DIR}" "${ARCH}" "${AMP}" <<'PY'
import sys, time, torch
sys.path.insert(0, sys.argv[1])
from egomatch.decoupler import EpiHDec
from egomatch.synthetic import synthetic_batch
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "tools"))
from eval_decoupler import latency_ms
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(sys.argv[3])
model = EpiHDec(sys.argv[2], pretrained=False).cuda().eval()
ms = latency_ms(model, 512, 640, dtype)
print(f"EpiHDec {sys.argv[2]} 512x640 {sys.argv[3]}: {ms:.1f} ms / pair -> {'PASS' if ms < 15 else 'FAIL'} (target < 15 ms, ideal < 10 ms)")
PY

echo "=== [S0-3] training-free roll anchor: pure rotation against real parallax ==="
TUM_DESK="${TUM_DESK:-${DATA_ROOT}/tum_rgbd/rgbd_dataset_freiburg1_desk}"
if [[ -d "${TUM_DESK}" ]]; then
    python "${EGOMATCH_DIR}/tools/anchor_report.py" --tum "${TUM_DESK}" --out "${OUT_DIR}/anchor_report.json"
else
    echo "  [skip] ${TUM_DESK} not found (STAGES=tum bash cloud/01_download_data.sh)"
fi
echo "[done] results in ${OUT_DIR}"
