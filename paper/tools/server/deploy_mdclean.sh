#!/usr/bin/env bash
set -uo pipefail
W=/data/egomatch_work; X=$W/tip_extra; Q=$W/queue; S=/tmp/tip_server
cp /tmp/hf_tree.json "$X/hf_tree.json"
cp "$S/landmark_check.py" "$S/mdclean_prepare.sh" "$S/pick_scenes_write.py" "$X/"
python3 "$X/pick_scenes_write.py"
cp "$S/zzzzzzzzz_mdc_megadepth1500.job" "$S/zzzzzzzzz_mdc_mdsweep.job" "$S/zzzzzzzzz_mdc_yfcc.job" "$Q/hold/"
cp "$S/zzzzzz_train_a_mdclean.job" "$Q/gpu1d/"
mv "$Q/hold/zzzzzz_train_seed1.job" "$Q/gpu1d/" && echo "seed1 training queued in gpu1d after mdclean"
chmod +x "$X/mdclean_prepare.sh"
setsid nohup bash "$X/mdclean_prepare.sh" > "$X/mdclean_prepare.log" 2>&1 < /dev/null &
sleep 20
echo "--- prepare log"; cat "$X/mdclean_prepare.log"
echo "--- gpu1d log"; tail -3 "$Q/logs/_worker_gpu1d.log"; cat "$Q/logs/zzzzzz_train_a_mdclean.log" 2>/dev/null
ls "$Q/hold" | grep -E 'mdc|seed1'
