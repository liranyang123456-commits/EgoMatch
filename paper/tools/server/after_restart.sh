#!/usr/bin/env bash
# After the container restart of 2026-12-12 12:07: measure the idle latency first, while neither the GPU nor the CPU is
# loaded, then resume the MegaDepth repack (it skips finished scenes) that feeds the scene-disjoint training.
set -uo pipefail
export EGOMATCH_DIR=/data/coding/egomatch EGOMATCH_WORKSPACE=/data/egomatch_work
export EGOMATCH_DATA=/data/egomatch_work/datasets EGOMATCH_WEIGHTS=/data/egomatch_work/weights EGOMATCH_REPOS=/data/egomatch_work/repos
export EGOMATCH_RUNS=/data/egomatch_work/runs EGOMATCH_RESULTS=/data/egomatch_work/results
export EGOMATCH_WEIGHTS_DIR=/data/egomatch_work/weights/dinov2_vitb14 TORCH_HOME=/data/egomatch_work/weights/hub
X=/data/egomatch_work/tip_extra
echo "=== latency on an idle machine  $(date '+%F %T')  load: $(cut -d' ' -f1-3 /proc/loadavg)  GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
timeout 1500 bash "$X/epihdec_latency_idle.job"
timeout 1500 bash "$X/vggt_latency_idle.job"
echo "=== latency done  $(date '+%F %T')  load: $(cut -d' ' -f1-3 /proc/loadavg)"
bash "$X/mdclean_prepare.sh" >> "$X/mdclean_prepare.log" 2>&1
echo "=== prepare finished  $(date '+%F %T')"
