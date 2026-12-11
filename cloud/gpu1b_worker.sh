#!/usr/bin/env bash
# Worker of lane gpu1b (the second lane of the second A100; zcode, 2026-12-10): the standard worker of cloud/queue.sh bound
# to CUDA device 1, like gpu1_worker.sh.  It lives on the data disk because /tmp is wiped by a container restart.  Start
# after a restart (ensure_queue.sh knows neither gpu1 nor gpu1b):
#   tmux new-session -d -s egomatch_queue_gpu1b "bash /data/egomatch_work/queue/gpu1b_worker.sh >> /data/egomatch_work/queue/logs/_worker_gpu1b.log 2>&1"
export CUDA_VISIBLE_DEVICES=1
exec bash /data/coding/egomatch/cloud/queue.sh /data/egomatch_work _worker gpu1b
