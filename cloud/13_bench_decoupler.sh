#!/usr/bin/env bash
# Model-arm benchmark of ONE trained EpiHDec checkpoint on compact subsets of the benchmarks: the adapters (de-roll,
# image warp, attention bias and its isotropic / gate-free variants) for two matchers, with and without a camera
# roll.  The same protocol serves every ablation run (tools/decoupler_table.py compares them) and the S1 milestones.
#   bash cloud/13_bench_decoupler.sh /data/egomatch_work runs/s1_epihdec_512x640/checkpoint_step0020000.pt s1_step20000
# Environment: BENCHES (default scannet1500 megadepth1500 hpatches tum 7scenes; 7-Scenes: 15 pairs per scene), STEP (10:
#   every 10th pair), METHODS
#   ("sp_lg eloftr"), ARMS (see below), ROLL ("0 60"), WORKERS (8).  Results: <results>/decoupler/<name>/<bench>/.
# Attention biases need an adapter, which the sparse matchers of the planar benchmark do not have: HPatches drops them.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${1:?workspace}"
CKPT="${2:?path to a trained EpiHDec checkpoint}"
NAME="${3:?name of the result directory}"
source "${SCRIPT_DIR}/common.sh"
egomatch_activate "${WORKSPACE}"
export EGOMATCH_REPOS="${WORKSPACE}/repos"
DATA="${EGOMATCH_DATA:-${WORKSPACE}/datasets}"
METHODS="${METHODS:-sp_lg eloftr}"
ARMS="${ARMS:-raw deroll_model warp_model bias_model bias_model_iso bias_model_nogate}"
ROLL="${ROLL:-0 60}"
STEP="${STEP:-10}"
OUT="${EGOMATCH_RESULTS:-${WORKSPACE}/results}/decoupler/${NAME}"
mkdir -p "${OUT}"
[[ -f "${CKPT}" ]] || { echo "checkpoint ${CKPT} not found" >&2; exit 1; }
fail=""
for bench in ${BENCHES:-scannet1500 megadepth1500 hpatches tum 7scenes egodeform}; do
    case "${bench}" in
        scannet1500) root="${DATA}/scannet_1500"; variant=indoor; extra=(--step "${STEP}") ;;
        megadepth1500) root="${DATA}/megadepth_1500"; variant=outdoor; extra=(--step "${STEP}") ;;
        hpatches) root="${DATA}/hpatches/extracted"; variant=outdoor; extra=(--split all --step "${STEP}") ;;
        tum) root="${DATA}/tum_rgbd"; variant=indoor; extra=(--per-stride 10) ;;
        7scenes) egomatch_wait_file "${DATA}/7scenes/.complete" 7200 || { echo "7-Scenes not complete: skipped"; continue; }
                  root="${DATA}/7scenes"; variant=indoor; extra=(--per-scene 15) ;;
        egodeform) root="${DATA}/egodeform_stride16"; variant=indoor; extra=(--per-scene 1) ;;   # endoscopy simulation, held-out scenes
        scared) egomatch_wait_file "${DATA}/scared/.complete" 3600 || { echo "SCARED not prepared: skipped"; continue; }
                 root="${DATA}/scared"; variant=indoor; extra=(--per-scene 2) ;;                 # real laparoscopy
        *) echo "unknown bench ${bench}" >&2; fail="${fail} ${bench}"; continue ;;
    esac
    arms="${ARMS}"
    [[ "${bench}" == "hpatches" ]] && arms="$(echo "${ARMS}" | tr ' ' '\n' | grep -v '^bias_' | tr '\n' ' ')"
    echo "=== ${NAME}: ${bench} (roll ${ROLL})  $(date '+%F %T')"
    python "${SCRIPT_DIR}/../tools/run_bench.py" --bench "${bench}" --root "${root}" --roma-variant "${variant}" "${extra[@]}" \
        --methods ${METHODS} --arms ${arms} --roll ${ROLL} --epihdec "${CKPT}" --workers "${WORKERS:-8}" \
        --out "${OUT}/${bench}" || fail="${fail} ${bench}"
done
echo "=== table  $(date '+%F %T')"
python "${SCRIPT_DIR}/../tools/decoupler_table.py" "$(dirname "${OUT}")" --runs "${NAME}" || true
if [[ -z "${fail}" ]]; then
    > "${OUT}/.done"                  # every benchmark finished: the marker later jobs check
else
    echo "incomplete:${fail}" >&2
    exit 1
fi
