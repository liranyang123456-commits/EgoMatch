# Scene-disjoint retraining and RoMa v2 with EpiHDec-X

`mdclean_prepare.sh` downloads the 140 MegaDepth scenes of the `glue-factory` clean training list (`pick_scenes_write.py`), converts them with `tools/prep_megadepth_repack.py` under the RAM-aware scheduler `mdclean_repack_sched.sh` (`prep_megadepth_repack_fast.py` provides a multi-process implementation with identical output), and excludes any scene matched to a YFCC100M or MegaDepth-1500 landmark by DINOv2 retrieval (`landmark_check.py`). It writes `datasets_mdclean/READY` upon completion.

`train_mdclean.job` trains EpiHDec-X on the resulting 2.51M scene-disjoint pairs using the identical two-stage recipe as the primary model, and `mdc_*.job` evaluate it across MegaDepth-1500, YFCC100M, and the six-domain roll sweeps.

`tip_romav2x.py` de-rolls target view `I_B` of exported roll pairs using the roll angle predicted by EpiHDec-X, runs external RoMa v2 on the canonicalized pair, and maps correspondences back to rolled coordinates for scoring via `tools/bench_import.py` (`romav2x*.job`).

Update the `/data/egomatch_work` workspace root in the job scripts to match your local environment.
