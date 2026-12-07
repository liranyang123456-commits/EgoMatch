"""probes/solver_probe.py -- the closed-form pose solver on real held-out pairs with GROUND-TRUTH cell correspondences
(and, optionally, with a checkpoint's own matches): is the depth-implied correspondence consistent with the ground-truth
pose, how planar are the scenes, and how far the refined rotation is from the truth -- the solver as it was (token and
homography seeds only) against the solver with its own seeds (eight-point candidates + sampled minimal sets).

usage (main venv, no model needed):
    python probes/solver_probe.py <pairs per source> [source ...]          sources: megadepth scannet
"""
import sys

sys.path.insert(0, "/data/coding/egomatch")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from egomatch import data as D  # noqa: E402
from egomatch import geometry as G  # noqa: E402
from egomatch.losses import make_targets  # noqa: E402

ROOT = "/data/egomatch_work/datasets"
SPECS = {
    "megadepth": f"megadepth:{ROOT}/megadepth_1500/images/megadepth_test_1500:index={ROOT}/megadepth_1500/index:min_overlap=0.1",
    "scannet": f"scannet:{ROOT}/scannet_1500/images/scannet_test_1500:index={ROOT}/scannet_1500/index:min_overlap=0.1",
}
# label, LM steps, inlier radius px, own seeds of the solver, sampled sets
CONFIGS = [("as it was: 4 steps, token / homography seeds only", 4, 8.0, False, 384),
           ("new: 4 steps, + eight-point + 384 sampled sets", 4, 8.0, True, 384),
           ("new: 8 steps", 8, 8.0, True, 384),
           ("new: 4 steps, 1536 sampled sets", 4, 8.0, True, 1536)]


def angle(u, v):
    return torch.rad2deg(torch.acos(torch.nn.functional.cosine_similarity(u, v, dim=1).clamp(-1.0, 1.0)))


def main():
    n = int(sys.argv[1])
    names = sys.argv[2:] or ["megadepth", "scannet"]
    torch.manual_seed(0)
    print("ground-truth correspondences (1/16 cells) | rotation errors are medians over the pairs", flush=True)
    for name in names:
        dataset = D.build_datasets([SPECS[name]], (512, 640), None)[0]
        rot_h, hyp, rows = [], [], {c[0]: [] for c in CONFIGS}
        dirs = {c[0]: [] for c in CONFIGS}
        inl_gt, inl_h, ig_pairs, ih_pairs = [], [], [], []
        for index, batch in enumerate(DataLoader(dataset, batch_size=2, shuffle=False, num_workers=2)):
            if 2 * index >= n:
                break
            batch = {k: v.cuda() for k, v in batch.items()}
            vt = make_targets(batch)
            keep = vt["valid_pose"] > 0.5
            if not keep.any():
                continue
            B = int(keep.sum())
            pts, tgt, w = vt["cells"][keep], vt["target_cells"][keep], vt["cell_valid"][keep].float()
            K0, K1, R_gt, u_gt = vt["K0"][keep], vt["K1"][keep], vt["R"][keep], vt["u_gt"][keep]
            # 1. the ground truth against itself: Sampson distance of the true correspondences under the true pose,
            #    and residual of the best homography (how planar the scene is)
            F_gt = G.fundamental_from_E(G.essential_from_Ru(R_gt, u_gt), K0, K1)
            d = G.sampson_distance(F_gt, pts, tgt).abs()
            ig_pairs.append(((d < 4.0).float() * w).sum(1) / w.sum(1).clamp_min(1.0))
            H, _ = G.fit_homography(pts, tgt, w, iters=4, return_stats=True)
            dh = torch.linalg.vector_norm(G.transform_pts(H, pts) - tgt, dim=-1)
            ih_pairs.append(((dh < 4.0).float() * w).sum(1) / w.sum(1).clamp_min(1.0))
            rot_h.append(G.rotation_error_deg(R_gt, G.decompose_rotation(H, K0)))
            has_t = torch.linalg.vector_norm(vt["t"][keep], dim=1) > 0.02
            # 2. the sampled hypotheses on their own (before any refinement)
            R_hyp, u_hyp = G.sampled_pose_hypotheses(pts, tgt, w, K0, K1, inlier_px=8.0)
            hyp.append(torch.stack([G.rotation_error_deg(R_gt, R_hyp[:, k]) for k in range(R_hyp.shape[1])], 1).min(1).values)
            # 3. the solver, as it was and with its own seeds
            eye3 = torch.eye(3, device=pts.device)[None].expand(B, -1, -1)
            well = G.homography_is_well_behaved(H, 512, 640)
            R_hd = torch.where(well[:, None, None], G.decompose_rotation(H, K0), eye3)
            h_conf = torch.where(well, G.homography_confidence(H, pts, tgt, w), torch.zeros_like(well, dtype=torch.float32))
            u_hd = G.translation_from_homography(H, R_hd, K0, K1)[0]
            folds = [eye3[:1].expand(B, -1, -1)] + [G.rot_z(torch.full((B,), a, device=pts.device)) for a in (90.0, -90.0, 180.0)]
            R_seeds = torch.stack(folds + [f @ R_hd for f in folds], 1)                    # the token's seed replaced by the identity
            axes = torch.eye(3, device=pts.device)
            u_seeds = torch.stack([u_hd, -u_hd] + [axes[i][None].expand(B, -1) for i in range(3)]
                                  + [-axes[i][None].expand(B, -1) for i in range(3)], 1)
            n_r, n_u = R_seeds.shape[1], u_seeds.shape[1]
            grid = (R_seeds[:, :, None].expand(B, n_r, n_u, 3, 3).reshape(B, n_r * n_u, 3, 3),
                    u_seeds[:, None, :].expand(B, n_r, n_u, 3).reshape(B, n_r * n_u, 3))
            for label, iters, inlier_px, own, samples in CONFIGS:
                R_ref, u_ref, _, _, _, _ = G.estimate_relative_pose(pts, tgt, w, K0, K1, *grid, iters=iters, inlier_px=inlier_px,
                                                                    linear_seeds=own, samples=samples, reference=(R_hd, h_conf))
                r = G.rotation_error_deg(R_gt, R_ref)
                rows[label].append(r)
                dirs[label].append(torch.where(has_t, angle(u_ref, u_gt), torch.full_like(r, float("nan"))))
        if not rot_h:
            print(f"{name}: no pair with a valid pose", flush=True)
            continue
        cat = lambda v: torch.cat(v).float().cpu().numpy()
        rh, hypn, ig, ih = cat(rot_h), cat(hyp), cat(ig_pairs), cat(ih_pairs)
        print(f"{name:9s} pairs {len(rh)} | Sampson of the true correspondences under the true pose < 4 px on {100 * ig.mean():.1f} % of the cells "
              f"| best homography within 4 px on {100 * ih.mean():.1f} % of the cells | rotation error of the homography decomposition: "
              f"median {np.median(rh):.1f} deg | best of the 4 sampled hypotheses alone: median {np.median(hypn):.2f} deg, "
              f"within 2 / 5 / 15 deg {int((hypn < 2).sum())} / {int((hypn < 5).sum())} / {int((hypn < 15).sum())} of {len(hypn)}", flush=True)
        for label, _, _, _, _ in CONFIGS:
            r, dd = cat(rows[label]), cat(dirs[label])
            print(f"          {label:52s}: rotation median {np.median(r):5.2f} deg, within 2 / 5 / 15 deg {int((r < 2).sum())} / {int((r < 5).sum())} / {int((r < 15).sum())}"
                  f" of {len(r)} | direction median {np.nanmedian(dd):6.1f} deg, within 10 deg {int((dd < 10).sum())}", flush=True)


if __name__ == "__main__":
    main()
