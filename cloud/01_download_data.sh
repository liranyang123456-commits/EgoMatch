#!/usr/bin/env bash
# Stage 01: Download evaluation benchmarks & public datasets into isolated directories.
# Each downloaded archive is placed and extracted into its own dedicated directory.
#
# Usage:
#   bash cloud/01_download_data.sh /data/egomatch_work/datasets
#   HF_ENDPOINT=https://hf-mirror.com bash cloud/01_download_data.sh /data/egomatch_work/datasets
#   STAGES="megadepth scannet" bash cloud/01_download_data.sh /data/egomatch_work/datasets   # a subset of the stages
#   GITHUB_PREFIX=https://ghfast.top/ bash cloud/01_download_data.sh /data/egomatch_work/datasets   # relay for github releases
# Stages: megadepth (MegaDepth-1500, 0.6 GB) | scannet (ScanNet-1500, 1.1 GB) | hpatches (4 GB) | tum (5 sequences)
#         bonn (Bonn RGB-D Dynamic, 16 GB download; the archive is deleted after extraction)
#         seven_scenes (7-Scenes, held-out indoor RGB-D with pose + depth, 21 GB)
#         tum_more (thirteen more TUM sequences as indoor training data, about 12 GB)
set -euo pipefail

DATA_ROOT="${1:-$HOME/egomatch_work/datasets}"
HF_BASE="${HF_ENDPOINT:-https://huggingface.co}"
GITHUB_PREFIX="${GITHUB_PREFIX:-}"          # e.g. https://ghfast.top/ -- prepended to github.com release URLs
STAGES="${STAGES:-megadepth scannet hpatches tum}"
mkdir -p "${DATA_ROOT}"
want() { [[ " ${STAGES} " == *" $1 "* ]]; }

download_file() {
    local url="$1"
    local dst="$2"
    mkdir -p "$(dirname "${dst}")"
    if [[ -f "${dst}" ]]; then
        echo "  [skip] ${dst}"
        return
    fi
    if [[ -n "${GITHUB_PREFIX}" && "${url}" == https://github.com/* ]]; then
        url="${GITHUB_PREFIX}${url}"
    fi
    # The size of the partial file must equal the server's content-length before it gets its final name: foreign
    # servers cut the connection every few minutes, and a cut can look like a complete transfer.
    local remote have n=0
    remote="$(curl -sIL -m 60 "${url}" | tr -d '\r' | awk 'tolower($1) == "content-length:" {n = $2} END {print n}' || true)"
    while true; do
        have="$(stat -c %s "${dst}.part" 2>/dev/null || echo 0)"
        if [[ -n "${remote}" && "${have}" -eq "${remote}" ]]; then
            break
        fi
        echo "  [get]  ${url} -> ${dst}  (attempt $(( n + 1 )), $(( have / 1048576 )) of $(( ${remote:-0} / 1048576 )) MB)"
        if [[ -z "${remote}" ]]; then                                  # no size announced: one plain transfer
            curl -fsSL --retry 3 --retry-delay 3 -o "${dst}.part" "${url}" && break
        else
            curl -fsSL -C - --speed-limit 20000 --speed-time 60 -o "${dst}.part" "${url}" || true
        fi
        if [[ "$(stat -c %s "${dst}.part" 2>/dev/null || echo 0)" -le "${have}" ]]; then
            rm -f "${dst}.part"                                        # nothing gained (416, reset, ...): start over
        fi
        n=$(( n + 1 ))
        if (( n >= 300 )); then
            echo "  [fail] ${dst}"
            return 1
        fi
        sleep 3
    done
    mv -f "${dst}.part" "${dst}"                                          # get the final name
}

if want megadepth; then
    echo "=== [MegaDepth-1500] test set (Parskatt/RoMa storage release: LoFTR-format scene indices + undistorted images/depths) ==="
    MEGA_DIR="${DATA_ROOT}/megadepth_1500"
    mkdir -p "${MEGA_DIR}/index" "${MEGA_DIR}/images"
    for npz in 0015_0.1_0.3.npz 0015_0.3_0.5.npz 0022_0.1_0.3.npz 0022_0.3_0.5.npz 0022_0.5_0.7.npz; do
        download_file \
            "https://github.com/Parskatt/storage/releases/download/mega1500/${npz}" \
            "${MEGA_DIR}/index/${npz}"
    done
    download_file \
        "https://github.com/Parskatt/storage/releases/download/mega1500/megadepth_test_1500.tar" \
        "${MEGA_DIR}/megadepth_test_1500.tar"
    if [[ ! -f "${MEGA_DIR}/images/.extracted" ]]; then
        tar -xf "${MEGA_DIR}/megadepth_test_1500.tar" -C "${MEGA_DIR}/images"
        touch "${MEGA_DIR}/images/.extracted"
    fi
fi

if want scannet; then
    echo "=== [ScanNet-1500] test set (Parskatt/RoMa storage release) ==="
    SCAN_DIR="${DATA_ROOT}/scannet_1500"
    mkdir -p "${SCAN_DIR}/index" "${SCAN_DIR}/images"
    download_file \
        "https://github.com/Parskatt/storage/releases/download/scannet1500/test.npz" \
        "${SCAN_DIR}/index/test.npz"
    download_file \
        "https://github.com/Parskatt/storage/releases/download/scannet1500/scannet_test_1500.tar" \
        "${SCAN_DIR}/scannet_test_1500.tar"
    if [[ ! -f "${SCAN_DIR}/images/.extracted" ]]; then
        tar -xf "${SCAN_DIR}/scannet_test_1500.tar" -C "${SCAN_DIR}/images"
        touch "${SCAN_DIR}/images/.extracted"
    fi
fi

if want hpatches; then
    echo "=== [HPatches] vbalnt/hpatches on HuggingFace ==="
    HP_DIR="${DATA_ROOT}/hpatches"
    mkdir -p "${HP_DIR}/extracted"
    download_file \
        "${HF_BASE}/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip" \
        "${HP_DIR}/hpatches-sequences-release.zip"
    if [[ ! -f "${HP_DIR}/extracted/.extracted" ]]; then
        unzip -q -o "${HP_DIR}/hpatches-sequences-release.zip" -d "${HP_DIR}/extracted"
        touch "${HP_DIR}/extracted/.extracted"
    fi
fi

if want tum; then
    echo "=== [TUM RGB-D] static sequences (freiburg1_desk trains, freiburg2_desk is the held-out gate of S2) and the dynamic freiburg3_walking_* ==="
    TUM_DIR="${DATA_ROOT}/tum_rgbd"
    mkdir -p "${TUM_DIR}"
    declare -A TUM_URLS=(
        ["rgbd_dataset_freiburg1_desk"]="https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz"
        ["rgbd_dataset_freiburg2_desk"]="https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_desk.tgz"
        ["rgbd_dataset_freiburg3_walking_xyz"]="https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_xyz.tgz"
        ["rgbd_dataset_freiburg3_walking_halfsphere"]="https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_halfsphere.tgz"
        ["rgbd_dataset_freiburg3_walking_rpy"]="https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_rpy.tgz"
    )
    for seq in "${!TUM_URLS[@]}"; do
        seq_dir="${TUM_DIR}/${seq}"
        if [[ ! -d "${seq_dir}" ]]; then
            tgz="${TUM_DIR}/${seq}.tgz"
            download_file "${TUM_URLS[${seq}]}" "${tgz}" || {
                echo "  [warn] Failed to fetch ${seq} directly from TUM; mirror or upload manually."
                continue
            }
            mkdir -p "${TUM_DIR}/tmp_${seq}"
            tar -xzf "${tgz}" -C "${TUM_DIR}/tmp_${seq}"
            if [[ -d "${TUM_DIR}/tmp_${seq}/${seq}" ]]; then
                mv "${TUM_DIR}/tmp_${seq}/${seq}" "${seq_dir}"
            else
                mv "${TUM_DIR}/tmp_${seq}" "${seq_dir}"
            fi
            rm -rf "${TUM_DIR}/tmp_${seq}"
        else
            echo "  [skip] ${seq_dir}"
        fi
    done
fi

if want tum_more; then
    echo "=== [TUM RGB-D] thirteen more handheld indoor sequences as TRAINING data (static scenes, about 12 GB); the benchmark sequences freiburg2_desk and freiburg3_walking_* stay out"
    TUM_DIR="${DATA_ROOT}/tum_rgbd"
    mkdir -p "${TUM_DIR}"
    TUM_MORE=(
        freiburg1/rgbd_dataset_freiburg1_room freiburg1/rgbd_dataset_freiburg1_desk2 freiburg1/rgbd_dataset_freiburg1_360
        freiburg1/rgbd_dataset_freiburg1_plant freiburg1/rgbd_dataset_freiburg1_xyz freiburg1/rgbd_dataset_freiburg1_rpy
        freiburg2/rgbd_dataset_freiburg2_large_no_loop freiburg2/rgbd_dataset_freiburg2_large_with_loop
        freiburg2/rgbd_dataset_freiburg2_360_kidnap freiburg2/rgbd_dataset_freiburg2_pioneer_slam
        freiburg3/rgbd_dataset_freiburg3_long_office_household freiburg3/rgbd_dataset_freiburg3_structure_texture_near
        freiburg3/rgbd_dataset_freiburg3_structure_texture_far
    )
    for path in "${TUM_MORE[@]}"; do
        seq="${path##*/}"
        seq_dir="${TUM_DIR}/${seq}"
        if [[ -d "${seq_dir}/rgb" && -d "${seq_dir}/depth" ]]; then
            echo "  [skip] ${seq_dir}"
            continue
        fi
        tgz="${TUM_DIR}/${seq}.tgz"
        download_file "https://cvg.cit.tum.de/rgbd/dataset/${path}.tgz" "${tgz}" || {
            echo "  [warn] Failed to fetch ${seq}; re-run the stage to resume."
            continue
        }
        rm -rf "${TUM_DIR}/tmp_${seq}"
        mkdir -p "${TUM_DIR}/tmp_${seq}"
        tar -xzf "${tgz}" -C "${TUM_DIR}/tmp_${seq}"
        if [[ -d "${TUM_DIR}/tmp_${seq}/${seq}" ]]; then
            mv "${TUM_DIR}/tmp_${seq}/${seq}" "${seq_dir}"
        else
            mv "${TUM_DIR}/tmp_${seq}" "${seq_dir}"
        fi
        rm -rf "${TUM_DIR}/tmp_${seq}" "${tgz}"                        # the extracted frames are kept, the archive is not
        echo "  $(ls "${seq_dir}/rgb" 2>/dev/null | wc -l) rgb frames in ${seq_dir}"
    done
    du -sh "${TUM_DIR}"
fi

if want bonn; then
    echo "=== [Bonn RGB-D Dynamic] (Palazzolo et al., IROS 2019): TUM layout, 24 dynamic + 2 static sequences in one archive"
    BONN_DIR="${DATA_ROOT}/bonn"
    mkdir -p "${BONN_DIR}"
    download_file "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_dataset.zip" "${BONN_DIR}/rgbd_bonn_dataset.zip"
    marker="${BONN_DIR}/rgbd_bonn_dataset.zip.extracted"
    if [[ ! -f "${marker}" ]]; then
        unzip -q -o "${BONN_DIR}/rgbd_bonn_dataset.zip" -d "${BONN_DIR}"
        touch "${marker}"
        rm -f "${BONN_DIR}/rgbd_bonn_dataset.zip"      # the unzipped sequences are kept; the 16 GB archive is not
    fi
    ls "${BONN_DIR}"
fi

unzip_checked() {
    # unzip exits 1 for warnings: the 7-Scenes sequence archives carry a directory entry it grumbles about
    # ("ucsize <> csize 0 for STORED entry") and a Thumbs.db with a bad CRC.  What matters is that every file of the
    # archive is on disk afterwards, which is what is checked (python's zipfile stops at the bad CRC instead).
    local archive="$1" dir="$2" want have f
    unzip -q -o "${archive}" -d "${dir}" || true
    want="$(unzip -Z1 "${archive}" | grep -vc '/$')"
    have=0
    while read -r f; do [[ -f "${dir}/${f}" ]] && have=$(( have + 1 )); done < <(unzip -Z1 "${archive}" | grep -v '/$')
    [[ "${want}" -gt 0 && "${have}" -eq "${want}" ]] || { echo "unzip: ${have} of ${want} files of ${archive} are on disk" >&2; return 1; }
}

if want seven_scenes; then
    # 7-Scenes (Shotton et al., CVPR 2013; Microsoft Research, free for research, no registration): Kinect RGB-D of seven
    # rooms with the per-frame camera pose and depth of KinectFusion -- an indoor domain that is never a training
    # source, i.e. a held-out benchmark.  About 21 GB.  Every scene archive sits in its own directory and is deleted
    # after extraction (<scene>/seq-NN/frame-XXXXXX.{color,depth}.png, .pose.txt, calib.txt).
    SEVEN="${DATA_ROOT}/7scenes"
    for scene in chess fire heads office pumpkin redkitchen stairs; do
        if [[ -f "${SEVEN}/${scene}/.extracted" ]]; then continue; fi     # done earlier; the archives are deleted after
        if [[ ! -f "${SEVEN}/${scene}/seq-01.zip" ]]; then                # extraction, so they cannot be the skip test
            download_file "https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/${scene}.zip" \
                "${SEVEN}/${scene}/_archive/${scene}.zip"
            unzip_checked "${SEVEN}/${scene}/_archive/${scene}.zip" "${SEVEN}/${scene}"
            if [[ -d "${SEVEN}/${scene}/${scene}" ]]; then mv "${SEVEN}/${scene}/${scene}"/* "${SEVEN}/${scene}/"; rmdir "${SEVEN}/${scene}/${scene}"; fi
            rm -rf "${SEVEN}/${scene}/_archive"
        fi
        # A scene archive holds one zip per sequence (chess/seq-01.zip, ...), the frames are inside those:
        # seq-NN/frame-XXXXXX.{color,depth}.png and .pose.txt.  (Until 2026-12-05 only the scene archive was unpacked
        # and the stage looked complete with 68 files on disk.)
        for seq in "${SEVEN}/${scene}"/seq-*.zip; do
            [[ -f "${seq}" ]] || continue
            unzip_checked "${seq}" "${SEVEN}/${scene}"
            rm -f "${seq}"
        done
        > "${SEVEN}/${scene}/.extracted"
        echo "  ${scene}: $(ls -d "${SEVEN}/${scene}"/seq-*/ | wc -l) sequences, $(find "${SEVEN}/${scene}" -name "*.color.png" | wc -l) frames"
    done
    du -sh "${SEVEN}"/* | tr "\n" " "; echo
    touch "${SEVEN}/.complete"                                      # the benchmark jobs wait for this file
fi

cat <<EOF

========================================================================
Benchmark data root: ${DATA_ROOT}
Manual / ToS datasets required for Stage S1 full training (NOT auto-fetched):
  1. MegaDepth training scenes + LoFTR index (.npz, one file per scene):
     Follow zju3dv/LoFTR docs/TRAINING.md; place the images/depths under
       ${DATA_ROOT}/megadepth_train/   and the per-scene .npz under   ${DATA_ROOT}/megadepth_train/indices/
     RECOMMENDED: pre-resize MegaDepth images to max_edge=640 on local NVMe
     so CPU image decoding does not bottleneck the A100 80GB.
  2. ScanNet training scenes + LoFTR pair indices (.npz per scene with 'name' and 'score'):
     Requires signing the ScanNet Terms of Use (http://www.scan-net.org/).
     Place under: ${DATA_ROOT}/scannet_train/   and   ${DATA_ROOT}/scannet_train/indices/
  3. Bonn RGB-D Dynamic Dataset (Palazzolo et al., IROS 2019), stage "bonn" above
     (https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/): the archive has the TUM layout and no mask/ folders;
     the intrinsics are hard-coded in egomatch/data (fx 542.822841, fy 542.576870, cx 315.593520, cy 237.756098).
     Place under: ${DATA_ROOT}/bonn/rgbd_bonn_dataset/<sequence>/
  4. EgoDeform (private endoscopy simulation data):
     Sync H:\\ego_motion_re3D_data\\training_pairs\\expanded_v2_stride16  ->  ${DATA_ROOT}/egodeform_stride16/

After placing them run the data audit (model-free check of every reader):
  bash cloud/10_s0_analysis.sh <workspace>        # stage S0-0, or:
  python tools/audit_data.py --data <the same --data specs as the training>
========================================================================
EOF
