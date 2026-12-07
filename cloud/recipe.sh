#!/usr/bin/env bash
# The recipe of the main model (S2) that every ablation shares.  Source it after cloud/common.sh (the ablation jobs
# 030-037 and the main job 176 do) and set ONE setting of a single ablation after sourcing it.
#   S1_RUN             run folder whose batch file the ablations copy and whose final checkpoint they wait for
# The training switches of cloud/11_train_decoupler.sh that make the recipe (empty = off):
#   READOUT=local         the coarse similarity is read off local descriptors (a 1x1 + two 3x3 convolutions on the fused
#                         tokens, no attention, no position); the association blocks follow the read-off and only build
#                         the context and the geometry token.  Pilots p21 / p22 with the real targets (2026-12-06):
#                         validation coarse accuracy 0.558 (MegaDepth 0.889, ScanNet 0.391) against 0.25-0.29 for the
#                         tokens of self- and inter-view attention
#   SWEEP_DETACH=all      the sweep head's losses do not reach the matcher / the encoder (nor through the 1/8 features):
#                         only the matching loss and the token's own heads train the encoder
#   TOKEN_DETACH=1        ... and the token's heads train the association blocks only: the matching loss alone trains
#                         the encoder
#   FLOW_MODE=argmax      the matcher's read-off is the row maximum (+ 3x3 refinement), not the soft-argmax of a flat
#                         similarity (which points to the image centre)
#   COARSE_MIN_MOTION=4   the coarse loss supervises only cells whose true target lies >= 4 cells from the query's own
#                         cell AND from the pixel of B that shows the same point of the original image (the view
#                         augmentation shifts every image, so the own cell alone rewarded "where I was before the shift")
#   COARSE_COLUMNS=supervised   the column softmax of the coarse loss competes among the supervised cells only
#   MIN_SCALE=0.75        camera view augmentation (roll + shrink + shift of every training image, exact ground truth)
#   STRAIGHT_ROLL_MAX=15  pairs whose relative roll reaches 15 degrees get no matching or geometry loss (they are
#                         de-rolled first at test time); the roll head learns from every pair
#   ROLL_PROB=0.2         probability of a large camera roll per training image
#   LEARN_SCALE, LR_NEW   off / empty (learning rate 2e-4, a tenth on the fine-tuned ViT blocks)
# History: the first run (S1, 2026-12-04/05) and the pilots p0-p20 trained with a batch-wide bug in ``make_targets``
# (one simulation pair in a batch gave every MegaDepth / TUM sample a zero flow: their coarse target was the query's own
# cell), so none of their matcher numbers describe this recipe.  Fixed on 2026-12-06 01:25; the pose solver got its own
# seeds the same night (``estimate_relative_pose``: with exact correspondences its rotation error on MegaDepth fell from
# 15.5 to 0.04 deg).
# An ablation of a recipe switch sets it after sourcing:  source cloud/recipe.sh; SWEEP_DETACH=none   ("no detachment")
export S1_RUN="${S1_RUN:-s2_local_fixed_512x640}"
export READOUT="${READOUT:-local}" SWEEP_DETACH="${SWEEP_DETACH:-all}" FLOW_MODE="${FLOW_MODE:-argmax}" LEARN_SCALE="${LEARN_SCALE:-0}" LR_NEW="${LR_NEW:-}"
export TOKEN_DETACH="${TOKEN_DETACH:-1}" MIN_SCALE="${MIN_SCALE:-0.75}" COARSE_MIN_MOTION="${COARSE_MIN_MOTION:-4}"
export COARSE_COLUMNS="${COARSE_COLUMNS:-supervised}" STRAIGHT_ROLL_MAX="${STRAIGHT_ROLL_MAX:-15}" ROLL_PROB="${ROLL_PROB:-0.2}"
