#!/usr/bin/env bash
# Stage 02: baseline matchers -- python packages of the repositories cloned by 00_bootstrap.sh (UFM with its
# UniCeption submodule) and their pretrained weights.  Everything goes under the workspace:
#   weights/eloftr/eloftr_outdoor.ckpt          original EfficientLoFTR checkpoint (MegaDepth)
#   weights/roma/{roma_outdoor,roma_indoor}.pth RoMa
#   weights/lightglue_{superpoint,disk}/         HuggingFace transformers format (ETH-CVG)
#   weights/ufm_base/                            HuggingFace format (infinity1096/UFM-Base)
# XFeat ships its weights inside the repository (repos/accelerated_features/xfeat_weights).
# Usage:
#   GITHUB_PREFIX=https://ghfast.top/ HF_ENDPOINT=https://hf-mirror.com PIP_INDEX=<mirror> \
#     bash cloud/02_weights.sh /data/egomatch_work
#   KNOWN_REPOS=/data/egomatch_work/repos_upload bash cloud/02_weights.sh /data/egomatch_work   # use uploaded copies
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EGOMATCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE="${1:?workspace (made by 00_bootstrap.sh)}"
REPOS="${WORKSPACE}/repos"
WEIGHTS="${WORKSPACE}/weights"
EGOMATCH_PIP_WHEELS="${WORKSPACE}/.pip_wheels"
source "${SCRIPT_DIR}/common.sh"
egomatch_activate "${WORKSPACE}"
export PIP_CACHE_DIR="${WORKSPACE}/.pip_cache"
export GITHUB_PREFIX="${GITHUB_PREFIX:-}"

# The copies uploaded from the development machine carry the state the pilot study ran with (UFM's precision switch).
if [[ -n "${KNOWN_REPOS:-}" ]]; then
    for repo in UFM EfficientLoFTR LightGlue accelerated_features; do
        if [[ -d "${KNOWN_REPOS}/${repo}" ]]; then
            rm -rf "${REPOS}/${repo}"
            cp -r "${KNOWN_REPOS}/${repo}" "${REPOS}/${repo}"
        fi
    done
fi

echo "[1/2] Python packages of the baselines"
if [[ ! -f "${REPOS}/UFM/UniCeption/uniception/__init__.py" ]]; then
    git -C "${REPOS}/UFM" submodule update --init --depth 1 || echo "  [warn] could not fetch the UniCeption submodule" >&2
fi
python -m pip install -i "${PIP_INDEX}" --no-deps -e "${REPOS}/LightGlue" -e "${REPOS}/UFM/UniCeption" -e "${REPOS}/UFM"
python -m pip install -i "${PIP_INDEX}" accelerate safetensors jaxtyping scikit-learn omegaconf matplotlib loguru termcolor \
    yacs easydict warmup-scheduler pandas
EGOMATCH_REPOS="${REPOS}" python - <<'PY'
import importlib, os, sys
# EfficientLoFTR and XFeat are imported from their repository directories (as the pilot study does).
for repo in ("EfficientLoFTR", "accelerated_features"):
    sys.path.insert(0, os.path.join(os.environ["EGOMATCH_REPOS"], repo))
for name in ("lightglue", "uniception", "uniflowmatch", "src.loftr", "modules.xfeat"):
    importlib.import_module(name)
    print(f"  import ok: {name}")
PY

echo "[2/2] Pretrained weights"
egomatch_download "https://huggingface.co/xmanifold/efficient_loftr/resolve/main/eloftr_outdoor.ckpt" "${WEIGHTS}/eloftr/eloftr_outdoor.ckpt"
egomatch_download "https://github.com/Parskatt/storage/releases/download/roma/roma_outdoor.pth" "${WEIGHTS}/roma/roma_outdoor.pth"
egomatch_download "https://github.com/Parskatt/storage/releases/download/roma/roma_indoor.pth" "${WEIGHTS}/roma/roma_indoor.pth"
for f in config.json preprocessor_config.json model.safetensors; do
    egomatch_download "https://huggingface.co/ETH-CVG/lightglue_superpoint/resolve/main/${f}" "${WEIGHTS}/lightglue_superpoint/${f}"
    egomatch_download "https://huggingface.co/ETH-CVG/lightglue_disk/resolve/main/${f}" "${WEIGHTS}/lightglue_disk/${f}"
done
for f in config.json model.safetensors; do
    egomatch_download "https://huggingface.co/infinity1096/UFM-Base/resolve/main/${f}" "${WEIGHTS}/ufm_base/${f}"
done
ls -la "${WEIGHTS}" "${WEIGHTS}"/eloftr "${WEIGHTS}"/roma
echo "Done. Next: bash cloud/10_s0_analysis.sh ${WORKSPACE}"
