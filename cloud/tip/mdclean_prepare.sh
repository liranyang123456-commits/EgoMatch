#!/usr/bin/env bash
# MegaDepth training scenes disjoint from every test set: the 145 scenes of the glue-factory clean training list that
# the HF repack (yslan/3dscene_megadepth) carries -- no MegaDepth-1500 scene (0015, 0022), no Image Matching Challenge
# test / validation scene, no scene with low-quality depth.  Download, repack into the training layout, drop scenes that
# a DINOv2 retrieval check matches to a YFCC100M or MegaDepth-1500 landmark, and publish datasets_mdclean/READY.
set -uo pipefail
W=/data/egomatch_work; D=$W/datasets; X=$W/tip_extra
TARS=$D/md_clean_tars; REP=$D/megadepth_clean_repack; DST=$D/megadepth_clean_train; ROOT=$W/datasets_mdclean
mkdir -p "$TARS" "$REP" "$DST/indices" "$X/mdclean_prep"
# (2026-12-12 13:58, ZCode) one copy at a time: a second copy would repack the same scenes beside the first (twice the RAM)
exec 9> "$X/mdclean_prepare.lock"; flock -n 9 || { echo "another mdclean_prepare.sh is running: this copy exits  $(date '+%F %T')"; exit 0; }

dl() {
    local s=$1 url="https://hf-mirror.com/datasets/yslan/3dscene_megadepth/resolve/main/$1.tar" t
    [[ -f "$REP/.done_$s" ]] && return 0
    for t in 1 2 3 4 5 6; do
        curl -sL --retry 5 --retry-delay 20 -C - -o "$TARS/$s.tar" "$url"
        if tar xf "$TARS/$s.tar" -C "$REP" 2>/dev/null; then
            rm -f "$TARS/$s.tar"; touch "$REP/.done_$s"; echo "got $s $(date '+%F %T')"; return 0
        fi
        echo "retry $s ($t)"; (( t >= 3 )) && rm -f "$TARS/$s.tar"; sleep 30
    done
    echo "FAILED $s"
}
prep() {
    local s=$1
    [[ -f "$DST/indices/$s.npz" || -f "$DST/indices/excluded_$s.npz.off" ]] && return 0
    nice -n 15 python tools/prep_megadepth_repack.py --src "$REP" --dst "$DST" --scenes "$s" > "$X/mdclean_prep/$s.log" 2>&1 \
        || echo "prep failed $s"
}
export -f dl prep
export TARS REP DST X

echo "=== download $(wc -l < "$X/mdclean_scenes.txt") scenes  $(date '+%F %T')"
xargs -P 6 -I{} bash -c 'dl {}' < "$X/mdclean_scenes.txt"
echo "=== downloaded $(ls "$REP"/.done_* | wc -l)  $(date '+%F %T')"

cd /data/coding/egomatch
source cloud/common.sh
egomatch_activate "$W"
export EGOMATCH_WEIGHTS_DIR=$W/weights/dinov2_vitb14 OPENCV_IO_ENABLE_OPENEXR=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
echo "=== repack  $(date '+%F %T')"
# (2026-12-12 13:58, ZCode) replaced: ls "$REP" | grep -E '^[0-9]{4}$' | xargs -P 16 -I{} bash -c 'prep {}'  --
# 16 parallel scenes were 130 GB of RAM at 12:03 on 2026-12-12 and the container (125 GiB) was OOM-killed.  The tool keeps
# every depth map of a scene in RAM (largest scene 8.3 GB).  mdclean_repack_sched.sh starts scenes largest first under a RAM
# budget (REPACK_BUDGET_GB, default 64) with at most REPACK_PMAX (12) at a time, and exits 1 when a scene is left undone ->
# no READY on incomplete data (the xargs line went on to the landmark check whatever had failed).
bash "$X/mdclean_repack_sched.sh" || { echo "repack incomplete: READY is not written  $(date '+%F %T')"; exit 1; }
echo "=== repacked $(ls "$DST"/indices/*.npz | wc -l) indices  $(date '+%F %T')"

echo "=== landmark check  $(date '+%F %T')"
OMP_NUM_THREADS=16 python "$X/landmark_check.py" --rep "$REP" --ctrl "$D/megadepth_repack" --yfcc "$D/imc_pt" \
    --md1500 "$D/megadepth_1500" --out "$X/landmark_check.json" --exclude-out "$X/mdclean_excluded.txt" \
    || { echo "landmark check failed: READY is not written"; exit 1; }
while read -r s; do
    [[ -n "$s" && -f "$DST/indices/$s.npz" ]] && mv "$DST/indices/$s.npz" "$DST/indices/excluded_$s.npz.off" && echo "excluded $s"
done < "$X/mdclean_excluded.txt"

python - "$DST/indices" > "$X/mdclean_summary.json" <<'EOF'
import glob, json, os, sys
import numpy as np
out = {"scenes": 0, "images": 0, "pairs_ov02": 0, "pairs_ov03": 0, "per_scene": {}}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.npz"))):
    d = np.load(f, allow_pickle=True)
    ov = np.array([p[1] for p in d["pair_infos"]], float) if len(d["pair_infos"]) else np.zeros(0)
    s = os.path.basename(f)[:-4]
    out["per_scene"][s] = [int(len(d["image_paths"])), int(len(ov)), int((ov >= 0.3).sum())]
    out["scenes"] += 1; out["images"] += len(d["image_paths"]); out["pairs_ov02"] += len(ov); out["pairs_ov03"] += int((ov >= 0.3).sum())
print(json.dumps(out, indent=1))
EOF
head -6 "$X/mdclean_summary.json"

mkdir -p "$ROOT"
for e in "$D"/*; do
    n=$(basename "$e"); [[ "$n" == megadepth_train ]] && continue
    ln -sfn "$e" "$ROOT/$n"
done
ln -sfn "$DST" "$ROOT/megadepth_train"
touch "$ROOT/READY"
echo "=== READY  $(date '+%F %T')"
