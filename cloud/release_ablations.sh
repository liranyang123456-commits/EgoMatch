#!/usr/bin/env bash
# The ablation trainings wait in <workspace>/queue/hold/ while the main run (S1) trains.  They must not sit in the GPU lane
# before S1 has finished: if S1 died, the lane would start the next queued job, and the guard of an ablation ("S1 has not
# finished") exits 0, which marks the ablation done without a single step.
# They are released only when BOTH hold:
#   1. the final checkpoint of S1's run exists (S1_RUN of cloud/recipe.sh: runs/<S1_RUN>/checkpoint_step0100000.pt);
#   2. the recipe is confirmed: the marker file queue/hold/RECIPE_OK exists.  It is written once the pilot runs (jobs
#      170-175) have told which switches of cloud/recipe.sh the main run needs: the recipe of the first S1 run (its coarse
#      matcher did not learn) must not be ablated.
# Started in tmux ("egomatch_abl_release") by cloud/ensure_queue.sh as long as queue/hold holds an ablation job.
#   touch <workspace>/queue/hold/RECIPE_OK        once cloud/recipe.sh holds the confirmed recipe
# Only the ablation templates (*_abl_*.job) go into the GPU lane.  queue/hold also parks light evaluation jobs that
# wait for a checkpoint or an export (118, 119, 141, 149, 150-155, 160): they belong to the lanes gpu2 / gpu3 and are
# put back there by hand, else the training lane would run them one after another (2026-12-05 20:20).
set -uo pipefail
WORKSPACE="${1:?workspace}"
Q="${WORKSPACE}/queue"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
note=""
echo "$(date '+%F %T') waiting for S1's final checkpoint and a confirmed recipe (queue/hold/RECIPE_OK); held ablations: $(ls -1 "${Q}"/hold/*_abl_*.job 2>/dev/null | wc -l)"
while true; do
    source cloud/recipe.sh
    final="${WORKSPACE}/runs/${S1_RUN}/checkpoint_step0100000.pt"
    if [[ -f "${final}" && -f "${Q}/hold/RECIPE_OK" ]]; then
        n=0
        for job in "${Q}"/hold/*_abl_*.job; do
            [[ -f "${job}" ]] || continue
            mv "${job}" "${Q}/gpu/"
            n=$(( n + 1 ))
        done
        echo "$(date '+%F %T') ${final} exists and the recipe is confirmed: ${n} ablation job(s) moved from hold/ into the GPU lane"
        exit 0
    fi
    why="no final checkpoint of ${S1_RUN}"
    [[ -f "${final}" ]] && why="S1 has finished, but the recipe is not confirmed (no queue/hold/RECIPE_OK)"
    if [[ "${why}" != "${note}" ]]; then
        echo "$(date '+%F %T') still holding: ${why}"
        note="${why}"
    fi
    sleep 60
done
