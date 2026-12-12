#!/usr/bin/env bash
# Idle-GPU latency of EpiHDec-X and VGGT for the TIP runtime table.  Waits until no job other than the TIP trainings
# (RUN_NAME below) has used the GPU for five minutes; those trainings are then paused with SIGSTOP for the measurement
# (about 12 min) and resumed with SIGCONT, also if the measurement fails.
set -uo pipefail
export EGOMATCH_DIR=/data/coding/egomatch EGOMATCH_WORKSPACE=/data/egomatch_work
export EGOMATCH_DATA=/data/egomatch_work/datasets EGOMATCH_WEIGHTS=/data/egomatch_work/weights EGOMATCH_REPOS=/data/egomatch_work/repos
export EGOMATCH_RUNS=/data/egomatch_work/runs EGOMATCH_RESULTS=/data/egomatch_work/results
export EGOMATCH_WEIGHTS_DIR=/data/egomatch_work/weights/dinov2_vitb14 TORCH_HOME=/data/egomatch_work/weights/hub
X=/data/egomatch_work/tip_extra
MINE=" abl_cross_mdclean s3x_cross_mdclean abl_cross_seed1 s3x_cross_from_abl_seed1 "
paused=()
resume() { for p in "${paused[@]}"; do kill -CONT "$p" 2>/dev/null && echo "resumed $p"; done; paused=(); }
trap resume EXIT INT TERM

quiet=0; waited=0
while (( quiet < 5 )); do
    mine=(); foreign=0
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        rn=$(tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | sed -n 's/^RUN_NAME=//p' | head -n 1)
        if [[ -n "$rn" && "$MINE" == *" $rn "* ]]; then mine+=("$p"); else foreign=$((foreign + 1)); fi
    done
    if (( foreign == 0 )); then quiet=$((quiet + 1)); else quiet=0; fi
    sleep 60; waited=$((waited + 60))
    (( waited % 3600 == 0 )) && echo "waiting: ${foreign} foreign GPU process(es)  $(date '+%F %T')"
done
echo "=== no foreign GPU job for 5 min after ${waited} s; pausing TIP training process(es): ${mine[*]:-none}  $(date '+%F %T')"
for p in "${mine[@]}"; do kill -STOP "$p" && paused+=("$p"); done
sleep 20
echo "=== GPU now: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
timeout 1500 bash "$X/epihdec_latency_idle.job"
timeout 1500 bash "$X/vggt_latency_idle.job"
resume
echo "=== done $(date '+%F %T')"
