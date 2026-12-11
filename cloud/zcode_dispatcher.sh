#!/usr/bin/env bash
# zcode_dispatcher.sh (version of 2026-12-10 01:45): the follow-ups of the two cross trainings run in parallel on free lanes
# instead of one after another.  The jobs keep their own guard in queue/hold (egomatch_wait_file on the final checkpoint);
# this script only moves them, once the training has ended with exit 0:
#   after 247 (its own last line releases 241 into gpu):   242, 259 -> gpu2;  243, 269 -> gpu3;  258 -> gpu
#   after 251 (its own last line releases 252 into gpu1):  254, 270 -> gpu1b (the second lane of CUDA device 1);
#                                                           266 -> gpu;  256, 271 -> gpu2;  257, 267 -> gpu3;  253, 268 -> aux
# A training that ended with an error triggers nothing: the watchdog requeues it and the agent is called.
# Idempotent: it can be started again after a container restart (results/supervision/watch_cloud2.sh does that).
#   bash queue/zcode_dispatcher.sh /data/egomatch_work/queue        (tmux session zcode_dispatcher)
Q="${1:?the queue directory}"
mv_if() { [[ -f "${Q}/hold/$1" ]] && mv "${Q}/hold/$1" "${Q}/$2/" && echo "$(date '+%F %T') moved $1 -> $2"; return 0; }
done_ok() { local s; for s in "${Q}"/logs/$1_*.status; do [[ -f "${s}" ]] && grep -q '^exit=0 ' "${s}" && return 0; done; return 1; }
while true; do
    if [[ ! -f "${Q}/.zcode_disp247" ]] && done_ok 247; then
        mv_if 242_xcross_s3init_extremes.job gpu2
        mv_if 259_xcross_s3init_traj_rest.job gpu2
        mv_if 243_xcross_s3init_traj.job gpu3
        mv_if 269_xcross_s3init_bench_scan.job gpu3
        mv_if 258_xcross_s3init_bench_rest.job gpu
        touch "${Q}/.zcode_disp247"
        echo "$(date '+%F %T') the follow-ups of 247 are placed"
    fi
    if [[ ! -f "${Q}/.zcode_disp251" ]] && done_ok 251; then
        mv_if 254_xcross_traj.job gpu1b
        mv_if 270_xcross_bench_7s.job gpu1b
        mv_if 266_xcross_bench_tsim.job gpu
        mv_if 256_xcross_bench_rest.job gpu2
        mv_if 271_xcross_traj_xyz.job gpu2
        mv_if 257_xcross_traj_rest.job gpu3
        mv_if 267_xcross_extremes_tsim.job gpu3
        mv_if 253_xcross_extremes.job aux
        mv_if 268_xcross_traj_desk60.job aux
        touch "${Q}/.zcode_disp251"
        echo "$(date '+%F %T') the follow-ups of 251 are placed"
    fi
    sleep 30
done
