#!/usr/bin/env bash
# Stage 00: bootstrap the Linux cloud host for EgoMatch (EpiHDec).
# Usage:  bash cloud/00_bootstrap.sh /data/egomatch_work
#         PYTHON_BIN=/usr/bin/python3.10 bash cloud/00_bootstrap.sh /data/egomatch_work     # if python3 is too new
#         TORCH_INDEX=https://<pip mirror of pytorch wheels>/whl/cu121 bash cloud/00_bootstrap.sh /data/egomatch_work
#         PIP_INDEX=https://mirrors.aliyun.com/pypi/simple bash cloud/00_bootstrap.sh /data/egomatch_work   # other pip mirror
#         (PYTHON_BIN may be any Python 3.8-3.11, with or without ensurepip)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EGOMATCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE="${1:-$HOME/egomatch_work}"
VENV_DIR="${WORKSPACE}/.venv"
REPOS_DIR="${WORKSPACE}/repos"
WEIGHTS_DIR="${WORKSPACE}/weights/dinov2_vitb14"
PYTHON_BIN="${PYTHON_BIN:-python3}"
# Pinned on purpose: the package was developed and tested with these versions (Python 3.10, torch 2.2, timm 1.0.31).
TORCH_VERSION="2.2.0"
TORCHVISION_VERSION="0.17.0"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"

mkdir -p "${WORKSPACE}" "${REPOS_DIR}" "${WORKSPACE}/datasets" "${WORKSPACE}/runs" "${WORKSPACE}/weights"
export PIP_CACHE_DIR="${WORKSPACE}/.pip_cache"        # the system disk of a cloud container is small: keep caches here

echo "[1/6] GPU / driver / CPU / disk / tools"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nproc; df -h "${WORKSPACE}" | tail -n 1
for tool in git curl tar unzip; do
    command -v "${tool}" >/dev/null || echo "  [warn] '${tool}' not found:  sudo apt-get install -y git curl tar unzip"
done
# torch 2.2.0 has wheels for Python 3.8-3.11 only: fail here, before a 2 GB download.
PY_OK="$("${PYTHON_BIN}" -c 'import sys; print(1 if (3, 8) <= sys.version_info[:2] <= (3, 11) else 0)')"
if [[ "${PY_OK}" != "1" ]]; then
    echo "ERROR: torch ${TORCH_VERSION} has no wheel for $("${PYTHON_BIN}" --version 2>&1). Use Python 3.8-3.11, e.g." >&2
    echo "         PYTHON_BIN=/usr/bin/python3.10 bash cloud/00_bootstrap.sh ${WORKSPACE}" >&2
    exit 1
fi

echo "[2/6] Python environment at ${VENV_DIR} ($("${PYTHON_BIN}" --version 2>&1))"
PIP_INDEX="${PIP_INDEX:-https://pypi.org/simple}"
PIP_WHEELS="${WORKSPACE}/.pip_wheels"
mkdir -p "${PIP_WHEELS}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    if "${PYTHON_BIN}" -c "import ensurepip" >/dev/null 2>&1; then
        "${PYTHON_BIN}" -m venv "${VENV_DIR}"
    else
        # Minimal Python without ensurepip (container images): make the venv without pip, then install pip from its
        # wheel -- a wheel is a zip archive whose 'pip' entry point runs with the venv interpreter.
        "${PYTHON_BIN}" -m venv --without-pip "${VENV_DIR}"
        "${PYTHON_BIN}" -m pip download --no-deps -i "${PIP_INDEX}" -d "${PIP_WHEELS}" pip
        pip_wheel="$(ls "${PIP_WHEELS}"/pip-*.whl)"
        "${VENV_DIR}/bin/python" "${pip_wheel}/pip" install --no-index --no-deps "${pip_wheel}"
    fi
fi
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip wheel setuptools -i "${PIP_INDEX}"
python -m pip install "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" --index-url "${TORCH_INDEX}"
python -m pip install -i "${PIP_INDEX}" "numpy<2.0" scipy opencv-python-headless h5py pyyaml tqdm \
    kornia==0.8.2 timm==1.0.31 einops pytorch-lightning \
    "transformers==4.53.3" "huggingface_hub<1.0" poselib
python -c "import torch, timm, numpy, cv2; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| timm', timm.__version__, '| numpy', numpy.__version__, '| opencv', cv2.__version__)"

echo "[3/6] DINOv2 weights (official Meta release, one directory, loaded with weights_only=True)"
# ViT-B is the default semantic stream; ViT-S is the light ablation.  Re-download ViT-L yourself if needed:
#   https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth
mkdir -p "${WEIGHTS_DIR}"
download() {  # url dest
    [[ -f "$2" ]] && { echo "  [skip] $2"; return; }
    curl -fL -C - --retry 5 --retry-delay 3 -o "$2" "$1"
}
download https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth "${WEIGHTS_DIR}/dinov2_vitb14_pretrain.pth"
download https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth "${WEIGHTS_DIR}/dinov2_vits14_pretrain.pth"
export EGOMATCH_WEIGHTS_DIR="${WEIGHTS_DIR}"

echo "[4/6] Matcher baselines for the evaluation (each in its own directory; only LightGlue is installed here)"
clone_if_missing() {
    [[ -d "${REPOS_DIR}/$2" ]] && { echo "  [skip] $2"; return; }
    git clone --depth 1 "$1" "${REPOS_DIR}/$2"
}
clone_if_missing https://github.com/cvg/LightGlue.git LightGlue
clone_if_missing https://github.com/verlab/accelerated_features.git accelerated_features
clone_if_missing https://github.com/zju3dv/EfficientLoFTR.git EfficientLoFTR
clone_if_missing https://github.com/UniFlowMatch/UFM.git UFM
clone_if_missing https://github.com/Parskatt/RoMa.git RoMa
clone_if_missing https://github.com/xtcpete/rdd.git rdd
clone_if_missing https://github.com/chicleee/EDM.git EDM
python -m pip install -e "${REPOS_DIR}/LightGlue" --no-deps || true

echo "[5/6] Unit tests + precision check"
python -c "import torch; print('cuda', torch.cuda.is_available(), '| bf16', torch.cuda.is_bf16_supported(), '|', torch.cuda.get_device_name(0))"
for t in test_geometry test_conditioning test_data test_decoupler test_bench; do
    python "${EGOMATCH_DIR}/egomatch/tests/${t}.py"
done
python "${EGOMATCH_DIR}/egomatch/tests/test_decoupler.py" --measure | tail -n 4

echo "[6/6] Done. Next:  bash cloud/01_download_data.sh ${WORKSPACE}/datasets ;  then  bash cloud/10_s0_analysis.sh ${WORKSPACE}"
