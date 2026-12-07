#!/usr/bin/env bash
# Self-healing for the job queue: (re)start the tmux keeper and the workers of the lanes that have no worker.
# Called before every remote command by the local ssh helper, so a restarted container is noticed at the next login.
#   bash cloud/ensure_queue.sh /data/egomatch_work [lanes...]      (default lanes: gpu aux aux2 gpu2 gpu3)
set -uo pipefail
WORKSPACE="${1:?workspace}"
shift || true
lanes=("$@")
[[ ${#lanes[@]} -eq 0 ]] && lanes=(gpu aux aux2 gpu2 gpu3)
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if ! tmux has-session -t =keeper 2>/dev/null; then
    tmux new-session -d -s keeper "sleep infinity" 2>/dev/null
    echo "egomatch: tmux keeper (re)started $(date '+%F %T')" >> "${WORKSPACE}/logs/queue_restarts.log"
fi
alive=()
for lane in "${lanes[@]}"; do            # a lane that the watchdog stopped for memory (MEMORY_BRAKE / GPU_BRAKE) stays down for 10 min
    if [[ -n "$(find "${WORKSPACE}/queue/${lane}" -maxdepth 1 \( -name MEMORY_BRAKE -o -name GPU_BRAKE \) -mmin -10 2>/dev/null)" ]]; then
        continue
    fi
    alive+=("${lane}")
done
if [[ ${#alive[@]} -gt 0 ]]; then
    bash cloud/queue.sh "${WORKSPACE}" start "${alive[@]}" 2>&1 | grep -v "already runs" >> "${WORKSPACE}/logs/queue_restarts.log"|true
fi
if ! tmux has-session -t =egomatch_watchdog 2>/dev/null; then
    tmux new-session -d -s egomatch_watchdog "bash '$(pwd)/cloud/watchdog.sh' '${WORKSPACE}' >> '${WORKSPACE}/logs/watchdog.log' 2>&1" 2>/dev/null
    echo "egomatch: watchdog (re)started $(date '+%F %T')" >> "${WORKSPACE}/logs/queue_restarts.log"
fi
# the ablations (hold/*_abl_*.job) wait in queue/hold until S1 has finished successfully (cloud/release_ablations.sh)
if ls "${WORKSPACE}"/queue/hold/*_abl_*.job > /dev/null 2>&1 && ! tmux has-session -t =egomatch_abl_release 2>/dev/null; then
    tmux new-session -d -s egomatch_abl_release "bash '$(pwd)/cloud/release_ablations.sh' '${WORKSPACE}' >> '${WORKSPACE}/logs/ablation_release.log' 2>&1" 2>/dev/null
    echo "egomatch: ablation release watcher (re)started $(date '+%F %T')" >> "${WORKSPACE}/logs/queue_restarts.log"
fi
