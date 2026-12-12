#!/usr/bin/env bash
W=/data/egomatch_work; X=$W/tip_extra; L=$W/queue/logs
echo "### mdclean: $(ls $W/datasets/megadepth_clean_repack/.done_* 2>/dev/null | wc -l)/145 downloaded, $(ls $W/datasets/megadepth_clean_train/indices/*.npz 2>/dev/null | wc -l) repacked"
tail -3 $X/mdclean_prepare.log
ls -la $W/datasets/md_clean_tars | tail -5
echo "### my jobs"
for n in zzzzzz_train_a_mdclean zzzzzz_train_seed1 zzzzzzzzz_tip_search_sim_ps3; do
  echo "== $n: $(ls $L | grep "^$n.status" | tr '\n' ' ')"; tail -2 $L/$n.log 2>/dev/null | cut -c1-200
done
echo "### worker logs"
for l in gpu gpu1 gpu1b gpu1c gpu1d gpu1f; do echo "$l: $(tail -1 $L/_worker_$l.log | cut -c1-160)"; done
echo "### GPU"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do echo "$p $(ps -p $p -o etime=,cmd= | cut -c1-110)"; done
tail -3 $X/latency_pause.log
