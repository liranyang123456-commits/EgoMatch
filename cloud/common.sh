# Helpers shared by the cloud scripts (sourced with ``source cloud/common.sh``; never executed on its own).
# ``EGOMATCH_DIR`` must point at the project root (the scripts set it before sourcing).
#
#   egomatch_activate WORKSPACE        activate the virtual environment made by 00_bootstrap.sh (Linux layout; a
#                                      Windows venv is accepted so that the scripts can be dry-run locally under Git Bash)
#   egomatch_amp                       "bf16" or "fp32", whatever the GPU supports
#   egomatch_sources DATA_ROOT         fill EGOMATCH_SPECS / EGOMATCH_WEIGHTS with the training sources that exist
#   egomatch_eval_specs DATA_ROOT [check]
#                                      fill EGOMATCH_EVAL with the held-out MegaDepth-1500 / ScanNet-1500 specs;
#                                      with ``check`` only sources whose first item can be read are kept

egomatch_activate() {
    if [[ -f "$1/.venv/bin/activate" ]]; then
        source "$1/.venv/bin/activate"
    elif [[ -f "$1/.venv/Scripts/activate" ]]; then
        source "$1/.venv/Scripts/activate"
    else
        echo "ERROR: no virtual environment under $1/.venv (run: bash cloud/00_bootstrap.sh $1)" >&2
        return 1
    fi
}

# Package index and mirrors (the cloud host reaches some CDNs at only 100 KB/s).
export PIP_INDEX="${PIP_INDEX:-https://pypi.org/simple}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

# egomatch_download URL DST
#   Resumable download; only complete files get DST (partial ones stay at DST.part).  GITHUB_PREFIX (e.g.
#   https://ghfast.top/) is put in front of github.com URLs and HF_ENDPOINT replaces https://huggingface.co.
egomatch_download() {
    local url="$1" dst="$2" remote
    mkdir -p "$(dirname "${dst}")"
    if [[ -f "${dst}" ]]; then
        echo "  [skip] ${dst}"
        return 0
    fi
    if [[ -n "${GITHUB_PREFIX:-}" && "${url}" == https://github.com/* ]]; then
        url="${GITHUB_PREFIX}${url}"
    fi
    if [[ "${url}" == https://huggingface.co/* && "${HF_ENDPOINT}" != https://huggingface.co ]]; then
        url="${HF_ENDPOINT}${url#https://huggingface.co}"
    fi
    echo "  [get]  ${url} -> ${dst}"
    # A server answers 416 when the range starts at or beyond its size, i.e. the partial file is already complete.
    remote="$(curl -sIL -m 60 "${url}" | tr -d '\r' | awk 'tolower($1) == "content-length:" {n = $2} END {print n}' || true)"
    if [[ -n "${remote}" && -f "${dst}.part" && "$(stat -c %s "${dst}.part")" == "${remote}" ]]; then
        mv -f "${dst}.part" "${dst}"
        echo "  [done] ${dst}"
        return 0
    fi
    if ! curl -fsSL -C - --retry 5 --retry-delay 3 -o "${dst}.part" "${url}"; then
        echo "  [warn] resuming ${dst} failed: downloading from the start" >&2
        rm -f "${dst}.part"
        curl -fsSL --retry 5 --retry-delay 3 -o "${dst}.part" "${url}"
    fi
    mv -f "${dst}.part" "${dst}"
}

# egomatch_make_venv DIR PYTHON   virtual environment at DIR made with PYTHON (3.8-3.11), also where PYTHON has no
#                                  ensurepip (container images): pip is then installed from a cached wheel
egomatch_make_venv() {
    local pip_wheel
    if [[ -x "$1/bin/python" ]]; then
        return 0
    fi
    if "$2" -c "import ensurepip" >/dev/null 2>&1; then
        "$2" -m venv "$1"
    else
        "$2" -m venv --without-pip "$1"
        mkdir -p "${EGOMATCH_PIP_WHEELS:?directory for the pip wheel}"
        pip_wheel="$(ls "${EGOMATCH_PIP_WHEELS}"/*.whl 2>/dev/null | head -n 1)"
        if [[ -z "${pip_wheel}" ]]; then
            "$2" -m pip download --no-deps -i "${PIP_INDEX}" -d "${EGOMATCH_PIP_WHEELS}" pip >/dev/null
            pip_wheel="$(ls "${EGOMATCH_PIP_WHEELS}"/*.whl | head -n 1)"
        fi
        "$1/bin/python" "${pip_wheel}/pip" install --no-index --no-deps "${pip_wheel}"
    fi
}

egomatch_amp() {
    python -c "import torch; print('bf16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'fp32')"
}

egomatch_wait_file() {
    # Block until a file exists (a dataset another job is still downloading); returns 0 when it appeared, 1 on timeout.
    # $2 = maximum number of seconds (default 3600).
    local waited=0
    while [[ ! -f "$1" ]]; do
        if (( waited >= ${2:-3600} )); then
            echo "gave up waiting for $1 after $(( waited / 60 )) min"
            return 1
        fi
        (( waited % 600 == 0 )) && echo "waiting for $1 ($(( waited / 60 )) min so far)  $(date '+%T')"
        sleep 60
        waited=$(( waited + 60 ))
    done
    return 0
}

egomatch_spec_ok() {
    python - "${EGOMATCH_DIR}" "$1" <<'PY' 2>/dev/null
import sys
sys.path.insert(0, sys.argv[1])
from egomatch import data as D
D.build_datasets([sys.argv[2]], (64, 64))[0][0]
PY
}

egomatch_sources() {
    local root="$1"
    EGOMATCH_SPECS=(); EGOMATCH_WEIGHTS=()
    # Sampling weights need not sum to one.  MegaDepth / ScanNet carry the rigid geometry, TUM / Bonn / EgoDeform the
    # dynamic and non-rigid residual; TUM defaults to the static desk sequence (the walking ones are evaluation data).
    if [[ -d "${root}/megadepth_train" ]]; then
        EGOMATCH_SPECS+=("megadepth:${root}/megadepth_train:index=${root}/megadepth_train/indices:min_overlap=0.3"); EGOMATCH_WEIGHTS+=(0.40)
    else
        echo "  [warn] ${root}/megadepth_train is missing: S1 would train on indoor / RGB-D sources only" >&2
    fi
    if [[ -d "${root}/scannet_train" ]]; then
        EGOMATCH_SPECS+=("scannet:${root}/scannet_train:index=${root}/scannet_train/indices:min_overlap=0.3"); EGOMATCH_WEIGHTS+=(0.30)
    else
        echo "  [warn] ${root}/scannet_train is missing (ScanNet ToS)" >&2
    fi
    if [[ "${TUM_EXTRA:-0}" == 1 ]]; then
        # Every static handheld sequence of stage "tum_more", each with the same weight: S3's real indoor data while the
        # ScanNet training scenes wait for the ToS (0.015 x 13 = 0.195 together).  Opt-in -- the S2 recipe and its
        # ablations sample the one desk sequence.  The benchmark sequences stay out, freiburg1_desk included since
        # 2026-12-06: it is one of the five sequences of the TUM benchmark (150 of its 750 pairs) and stage 1 trains on it,
        # so stage 2 must not repeat it; the paper's TUM column is read without that sequence for every method.
        for seq in "${root}"/tum_rgbd/rgbd_dataset_freiburg*; do
            name="$(basename "${seq}")"
            [[ -d "${seq}/rgb" && -d "${seq}/depth" && "${name}" != rgbd_dataset_freiburg1_desk && "${name}" != rgbd_dataset_freiburg2_desk && "${name}" != rgbd_dataset_freiburg3_walking_* ]] || continue
            EGOMATCH_SPECS+=("tum:${seq}"); EGOMATCH_WEIGHTS+=("${TUM_WEIGHT:-0.015}")
        done
    elif [[ -d "${TUM_SEQUENCE:-${root}/tum_rgbd/rgbd_dataset_freiburg1_desk}" ]]; then
        EGOMATCH_SPECS+=("tum:${TUM_SEQUENCE:-${root}/tum_rgbd/rgbd_dataset_freiburg1_desk}"); EGOMATCH_WEIGHTS+=(0.15)
    fi
    # The official Bonn archive extracts into bonn/rgbd_bonn_dataset/rgbd_bonn_<name> (24 dynamic + 2 static sequences).
    if [[ -d "${BONN_SEQUENCE:-${root}/bonn/rgbd_bonn_dataset/rgbd_bonn_balloon}" ]]; then
        EGOMATCH_SPECS+=("bonn:${BONN_SEQUENCE:-${root}/bonn/rgbd_bonn_dataset/rgbd_bonn_balloon}"); EGOMATCH_WEIGHTS+=(0.15)
    fi
    if [[ -d "${root}/egodeform_stride16" ]]; then
        # 20 of the 191 EgoDeform scenes are held out of every training run (egomatch/data/__init__.py::EGODEFORM_HOLDOUT):
        # the endoscopy benchmark of the paper (tools/run_bench.py --bench egodeform) evaluates on them.
        EGOMATCH_SPECS+=("egodeform:${root}/egodeform_stride16:exclude=holdout"); EGOMATCH_WEIGHTS+=(0.15)
    fi
    [[ ${#EGOMATCH_SPECS[@]} -gt 0 ]]
}

# Monitoring sources of S1 and the test benchmarks of the paper: watch the curves with them, never select a checkpoint.
egomatch_eval_specs() {
    local root="$1" images spec
    EGOMATCH_EVAL=()
    if [[ -d "${root}/megadepth_1500/index" ]]; then
        images="${root}/megadepth_1500/images"           # the RoMa archive extracts into megadepth_test_1500/<scene>
        [[ -d "${images}/megadepth_test_1500" ]] && images="${images}/megadepth_test_1500"
        EGOMATCH_EVAL+=("megadepth:${images}:index=${root}/megadepth_1500/index:min_overlap=0.1")
    fi
    if [[ -d "${root}/scannet_1500/index" ]]; then
        images="${root}/scannet_1500/images"
        [[ -d "${images}/scannet_test_1500" ]] && images="${images}/scannet_test_1500"
        EGOMATCH_EVAL+=("scannet:${images}:index=${root}/scannet_1500/index:min_overlap=0.1")
    fi
    if [[ "${2:-}" == "check" ]]; then
        EGOMATCH_EVAL_CHECKED=()
        for spec in "${EGOMATCH_EVAL[@]}"; do
            if egomatch_spec_ok "${spec}"; then
                EGOMATCH_EVAL_CHECKED+=("${spec}")
            else
                echo "  [warn] held-out source not readable on this machine, skipped: ${spec}" >&2
            fi
        done
        EGOMATCH_EVAL=("${EGOMATCH_EVAL_CHECKED[@]}")
    fi
    return 0
}
