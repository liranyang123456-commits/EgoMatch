#!/usr/bin/env bash
# Pause the RoMa v2 + EpiHDec-X job (its whole process tree, not the queue worker) until the idle-latency measurement of
# after_restart.sh has finished, then resume it.
X=/data/egomatch_work/tip_extra
tree() { local p=$1; echo "$p"; for c in $(pgrep -P "$p"); do tree "$c"; done; }
root=$(pgrep -f "bash /data/egomatch_work/queue/gpu1f/zzzzzzzzz_tip_romav2x.job" | head -n 1)
[[ -z "$root" ]] && { echo "job not running"; exit 0; }
pids=$(tree "$root")
kill -STOP $pids && echo "paused: $(echo $pids | tr '\n' ' ')  $(date '+%F %T')"
while ! grep -q "latency done" "$X/after_restart.log"; do sleep 20; done
pids=$(tree "$root")
kill -CONT $pids && echo "resumed: $(echo $pids | tr '\n' ' ')  $(date '+%F %T')"
