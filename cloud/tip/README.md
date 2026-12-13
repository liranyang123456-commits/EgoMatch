# Scene-disjoint retraining and RoMa v2 with EpiHDec-X

`mdclean_prepare.sh` downloads the MegaDepth scenes of the glue-factory clean training list from the HF repack
(`pick_scenes_write.py`), converts them with `tools/prep_megadepth_repack.py` under the RAM-aware scheduler
`mdclean_repack_sched.sh` (large scenes need tens of GB each; `prep_megadepth_repack_zcode_fast.py` is a
multi-process variant with identical output), and removes scenes that `landmark_check.py` (DINOv2 retrieval)
matches to a YFCC100M or MegaDepth-1500 landmark. It writes `datasets_mdclean/READY` only if every step completed.

`zzzzzz_train_a_mdclean.job` trains EpiHDec-X on that data with the recipe of the main model; the
`zzzzzzzzz_mdc_*` jobs evaluate it.

`tip_romav2x.py` un-rolls image B of exported roll pairs by the roll EpiHDec-X predicted, so that an external
matcher (RoMa v2) can be run on them, and maps its matches back for scoring with `tools/bench_import.py`
(`zzzzzzzzz_tip_romav2x*.job`).

The scripts use the paths of the A100 workspace (`/data/egomatch_work`); adapt them to your layout.
