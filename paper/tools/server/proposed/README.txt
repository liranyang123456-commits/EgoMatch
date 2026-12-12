Jobs proposed by the TIP agent on 2026-12-12 22:xx. They are NOT in any lane; the user / ZCode queues them.

1. zzzzzzzzz_tip_romav2x_hp29.job   (any idle GPU lane, e.g. gpu1f; about 5 min; RoMa v2 needs about 8 GB)
   RoMa v2 + EpiHDec-X on the 29 HPatches pairs of the SOTA table (the first run covered only 15 of them).
   Uses tip_extra/tip_romav2x.py (already on the server).

2. zzzzzzzzz_mdc_sweep_rest.job     (any idle GPU lane, e.g. gpu1e; it waits for runs/s3x_cross_mdclean/checkpoint_step0080000.pt)
   Roll sweeps of the scene-disjoint model on ScanNet-1500, TUM, 7-Scenes, endoscopy, HPatches (pairs of the SOTA table),
   SP+LG / ELoFTR / RoMa, arms raw + deroll_model, rolls 0-180.  Several hours of GPU; single-process, 4 loader workers,
   ordinary RAM (no repack-style memory use).

Already queued and released automatically (nothing to do): hold/zzzzzzzzz_mdc_{megadepth1500,mdsweep,yfcc}.job after the
scene-disjoint training, hold/zzzzzz_c247s1_*.job after the second-seed training.
