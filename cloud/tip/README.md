# Scene-disjoint retraining and RoMa v2 with EpiHDec-X

`mdclean_prepare.sh` downloads the MegaDepth scenes of the glue-factory clean training list from the HF repack
(`pick_scenes_write.py`), converts them with `tools/prep_megadepth_repack.py`, and removes scenes that
`landmark_check.py` (DINOv2 retrieval) matches to a YFCC100M or MegaDepth-1500 landmark. Run the conversion with
few parallel scenes: large scenes need tens of GB of RAM each.

`zzzzzz_train_a_mdclean.job` trains EpiHDec-X on that data with the recipe of the main model; the
`zzzzzzzzz_mdc_*` jobs evaluate it.

`tip_romav2x.py` un-rolls image B of exported roll pairs by the roll EpiHDec-X predicted, so that an external
matcher (RoMa v2) can be run on them, and maps its matches back for scoring with `tools/bench_import.py`
(`zzzzzzzzz_tip_romav2x*.job`).

The scripts use the paths of the A100 workspace (`/data/egomatch_work`); adapt them to your layout.
