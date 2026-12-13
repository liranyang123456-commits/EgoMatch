#!/usr/bin/env bash
# (ZCode, 2026-12-12 14:05, version 2) Size-aware scheduler for the repack step of mdclean_prepare.sh (called from there).
# The tool keeps every depth map of a scene TWICE in RAM (the list ``depths`` and the array ``stack``): measured on
# 2026-12-12 13:59 a scene takes 2.2-2.5 x the bytes of its depth maps (0007: 19.4 GB), so 16 parallel scenes were
# 130 GB at 12:03 and the container (125 GiB) was OOM-killed.  A scene is started only when
#     anonymous memory now + what the running scenes still have to load + 3 x the estimate of the new scene
#     <= REPACK_SOFT_GB (default 80; the limit of the container is 125 GiB),
# and at most REPACK_PMAX (14) run at a time (the pair mining of one scene is one core).  Order: REPACK_ORDER = small
# (smallest scene first) or big.  When the anonymous memory passes REPACK_GUARD_GB (100) the newest scene is stopped and
# tried again at the end.  Exit code 1 when a scene is left undone or an index does not load -> no READY then.
# Estimates: tip_extra/mdclean_mem_est_zcode.json (bytes of the depth maps of a scene).
# Tool: REPACK_TOOL (default tools/prep_megadepth_repack.py, the original).
set -o pipefail
W=/data/egomatch_work; D=$W/datasets; X=$W/tip_extra
REP=$D/megadepth_clean_repack; DST=$D/megadepth_clean_train
SOFT=${REPACK_SOFT_GB:-80}; PMAX=${REPACK_PMAX:-14}; GUARD=${REPACK_GUARD_GB:-100}; FACTOR=3; ORDER=${REPACK_ORDER:-big}
TOOL=${REPACK_TOOL:-tools/prep_megadepth_repack.py}
PY=/data/egomatch_work/.venv/bin/python
cd /data/coding/egomatch || exit 1
mkdir -p "$X/mdclean_prep"
if pgrep -f "megadepth_repack.*--scenes" >/dev/null; then
    echo "repack processes of another copy are running: this scheduler exits  $(date '+%F %T')"; exit 1
fi
anon_gb() { awk '/^anon /{printf "%d", ($2 + 5e8) / 1e9}' /sys/fs/cgroup/memory.stat; }
done_scene() { [[ -f "$DST/indices/$1.npz" || -f "$DST/indices/excluded_$1.npz.off" ]]; }
rss_mb() { local p; p=$(pgrep -f -- "--scenes $1\$" 2>/dev/null | head -n 1); if [[ -n "$p" ]]; then ps -o rss= -p "$p" | tr -d ' '; else echo 0; fi; }
prep() {                       # the unchanged body of prep() of mdclean_prepare.sh
    local s=$1
    done_scene "$s" && return 0
    nice -n 15 python "$TOOL" --src "$REP" --dst "$DST" --scenes "$s" > "$X/mdclean_prep/$s.log" 2>&1 \
        || echo "prep failed $s"
}
mapfile -t LIST < <("$PY" - <<'PY'
import glob, json, os
from PIL import Image
X = "/data/egomatch_work/tip_extra"; REP = "/data/egomatch_work/datasets/megadepth_clean_repack"
IDX = "/data/egomatch_work/datasets/megadepth_clean_train/indices"
e = json.load(open(X + "/mdclean_mem_est_zcode.json"))
rows = []
for s in sorted(os.listdir(REP)):
    if not s.isdigit() or os.path.isfile(f"{IDX}/{s}.npz") or os.path.isfile(f"{IDX}/excluded_{s}.npz.off"):
        continue
    if s not in e:
        n = px = 0
        for f in glob.glob(os.path.join(REP, s, "*", "*.jpg.jpg")):
            b = f[:-8]
            if os.path.isfile(b + ".jpg.exr") and os.path.isfile(b + ".jpg.safetensor"):
                n += 1
                with Image.open(f) as im:
                    px += im.size[0] * im.size[1]
        e[s] = {"images": n, "px": px, "gb": round(px * 4 / 1e9, 3), "done": False}
        json.dump(e, open(X + "/mdclean_mem_est_zcode.json", "w"), indent=0, sort_keys=True)
    rows.append((int(round(e[s]["gb"] * 1000)), s))
rows.sort(reverse=os.environ.get("REPACK_ORDER", "big") != "small")
for mb, s in rows:
    print(f"{s} {mb}")
PY
)
n=${#LIST[@]}; i=0; tick=0
pids=(); mbs=(); names=(); declare -A stopped=()
echo "=== repack v2: $n scenes to do, soft limit $SOFT GB of real memory (a new scene is admitted with 3 x its estimate), at most $PMAX parallel, guard $GUARD GB, order $ORDER, tool $TOOL  $(date '+%F %T')"
while (( i < n || ${#pids[@]} > 0 )); do
    for k in "${!pids[@]}"; do                   # what has finished is reaped (a zombie counts as finished)
        st=$(ps -o stat= -p "${pids[$k]}" 2>/dev/null)
        if [[ -z "$st" || "$st" == Z* ]]; then wait "${pids[$k]}" 2>/dev/null; pids[$k]=""; mbs[$k]=""; names[$k]=""; fi
    done
    q=(); qm=(); qn=()
    for k in "${!pids[@]}"; do [[ -n "${pids[$k]}" ]] && { q+=("${pids[$k]}"); qm+=("${mbs[$k]}"); qn+=("${names[$k]}"); }; done
    pids=("${q[@]}"); mbs=("${qm[@]}"); names=("${qn[@]}")
    a=$(anon_gb)
    if (( a > GUARD && ${#pids[@]} > 0 )); then
        k=$(( ${#pids[@]} - 1 )); s=${names[$k]}
        echo "guard: anonymous memory ${a} GB > ${GUARD} GB -> the newest scene $s is stopped and tried again at the end  $(date +%T)"
        pkill -TERM -P "${pids[$k]}"; sleep 5; pkill -KILL -P "${pids[$k]}"; stopped[$s]=$(( ${stopped[$s]:-0} + 1 ))
    fi
    growth=0
    for k in "${!pids[@]}"; do g=$(( FACTOR * ${mbs[$k]} - $(rss_mb "${names[$k]}") / 1000 )); (( g > 0 )) && growth=$((growth + g)); done
    while (( i < n && ${#pids[@]} < PMAX )); do
        s=${LIST[$i]% *}; m=${LIST[$i]#* }; need=$(( FACTOR * m ))
        (( ${#pids[@]} > 0 && a * 1000 + growth + need > SOFT * 1000 )) && break
        prep "$s" &
        pids+=($!); mbs+=($m); names+=($s); i=$((i + 1)); growth=$((growth + need))
        echo "start $s (est. $((m / 1000)).$((m % 1000 / 100)) GB of depth maps; running ${#pids[@]}; anon $a GB + $((growth / 1000)) GB still to load)  $(date +%T)"
        sleep 1
    done
    (( tick % 8 == 0 && ${#pids[@]} > 0 )) && echo "progress: $i of $n started, ${#pids[@]} running, anon $a GB  $(date +%T)"
    (( i >= n && ${#pids[@]} == 0 )) && break
    tick=$((tick + 1)); sleep 15
done
left=()
for row in "${LIST[@]}"; do s=${row% *}; done_scene "$s" || left+=("$s"); done
if (( ${#left[@]} > 0 )); then
    echo "=== ${#left[@]} scene(s) not done, one at a time: ${left[*]}  $(date +%T)"
    for s in "${left[@]}"; do [[ ${stopped[$s]:-0} -ge 2 ]] && { echo "NOT DONE (stopped by the guard twice): $s"; continue; }; prep "$s"; done
fi
"$PY" - <<'PY'
import glob, os
import numpy as np
IDX = "/data/egomatch_work/datasets/megadepth_clean_train/indices"
bad = []; ni = npair = 0
for f in sorted(glob.glob(IDX + "/[0-9][0-9][0-9][0-9].npz")):
    try:
        z = np.load(f, allow_pickle=True); a = len(z["image_paths"]); b = len(z["pair_infos"]); z.close()
        assert a > 0 and b > 0, (a, b)
        ni += a; npair += b
    except Exception as e:
        bad.append((os.path.basename(f), repr(e)[:70]))
print(f"index check: {len(glob.glob(IDX + '/[0-9][0-9][0-9][0-9].npz'))} scenes, {ni} images, {npair} pairs; not loadable: {len(bad)} {bad}")
raise SystemExit(1 if bad else 0)
PY
rc=$?
echo "=== repacked $(ls "$DST/indices" | grep -c -E '^[0-9]{4}\.npz$') scenes  rc=$rc  $(date '+%F %T')"
exit $rc
