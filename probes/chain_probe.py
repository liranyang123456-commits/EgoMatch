"""probes/chain_probe.py -- where the ego-flow error of a checkpoint comes from, link by link, on held-out pairs without
augmentation: the coarse matcher, the pose of the geometry token, the pose solver fed with the model's own matches
against ground-truth correspondences, and the sweep head under the model's own geometry against ground-truth geometry.
The solver's settings (polishing steps x radius) and the matches it gets (own / own on the covisible cells / the truth /
the truth with controlled noise) are varied to tell a noise-limited solver from structured matcher errors.

usage (main venv): python probes/chain_probe.py <run dir> <checkpoint passes step, 0 = newest> <pairs per source> [source ...]
                   sources: megadepth (default), scannet
                   --fine-along N / --fine-reach R: the second pass of the sweep head with N samples over +- R spacings
                   (default: what the checkpoint trained with; a checkpoint without it gets the pass at its init, a soft
                   arg-max of the sampled similarities -- what the pass buys before any training)
"""
import argparse
import glob
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from egomatch import data as D  # noqa: E402
from egomatch import geometry as G  # noqa: E402
from egomatch.decoupler import EpiHDec  # noqa: E402
from egomatch.losses import make_targets  # noqa: E402

ROOT = "/data/egomatch_work/datasets"
SPECS = {
    "megadepth": f"megadepth:{ROOT}/megadepth_1500/images/megadepth_test_1500:index={ROOT}/megadepth_1500/index:min_overlap=0.1",
    "scannet": f"scannet:{ROOT}/scannet_1500/images/scannet_test_1500:index={ROOT}/scannet_1500/index:min_overlap=0.1",
}
SOLVER_ATTRIBUTES = ("solver_steps", "solver_inlier_px", "solver_samples", "solver_polish_steps", "solver_polish_px")
# label, attributes of the solver, what the solver is fed: own / own_valid / gt / iid (the truth plus 3.5 px per axis).
# The polish variants set steps AND radius: a variant that sets the radius alone runs without polish when the model's own
# ``solver_polish_steps`` is 0 (the rows "polish 8 x 8 px" before 2026-12-06 were no-ops), and ``polish_px=None`` means
# the model's inlier radius (8 px).
RUNS = (("own, all cells", {}, "own"),
        ("own, covisible cells only (oracle mask)", {}, "own_valid"),
        ("GT cell centres of the covisible cells", {}, "gt"),
        ("GT + iid noise, no polish", {"solver_polish_steps": 0}, "iid"),
        ("GT + iid noise, polish 16 steps x 8 px", {"solver_polish_steps": 16}, "iid"),
        ("GT + iid noise, polish 16 steps x 4 px", {"solver_polish_steps": 16, "solver_polish_px": 4.0}, "iid"),
        ("own, all cells, no polish", {"solver_polish_steps": 0}, "own"),
        ("own, all cells, polish 16 steps x 8 px", {"solver_polish_steps": 16}, "own"),
        ("own, all cells, polish 16 steps x 4 px", {"solver_polish_steps": 16, "solver_polish_px": 4.0}, "own"),
        ("own, all cells, polish 16 steps x 2 px", {"solver_polish_steps": 16, "solver_polish_px": 2.0}, "own"),
        ("own, all cells, 1536 sampled sets", {"solver_samples": 1536}, "own"),
        ("own, all cells, 4096 sampled sets", {"solver_samples": 4096}, "own"),
        ("own, all cells, 16384 sampled sets", {"solver_samples": 16384}, "own"))


def angle(u, v):
    return torch.rad2deg(torch.acos(torch.nn.functional.cosine_similarity(u, v, dim=1).clamp(-1.0, 1.0)))


def ray_accuracy(vo, vt):
    dist2 = (vo["ray_targets"] - vt["ego_target_cells8"][:, None]).square().sum(-1)
    ok = vt["cell_static8"] & (dist2.min(dim=1).values < 16.0)
    pred = vo["ray_probs"].flatten(2).argmax(dim=1)
    return ((pred == dist2.argmin(dim=1)).float() * ok.float()).sum().item(), ok.float().sum().item()


def epe_of(vo, vt, key="flow_ego"):
    """mean ego-flow error over the pair's valid static pixels, per pair (NaN where a pair has none)."""
    if not vt["has_ego_pixels"].any():
        return [np.nan] * vt["ego_flow"].shape[0]
    mask = vt["valid_ego"] & vt["has_ego_pixels"][:, None, None, None]
    dist = torch.linalg.vector_norm(vo[key] - vt["ego_flow"], dim=1)
    m = mask[:, 0]
    per_pair = (dist * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp_min(1.0)
    per_pair = torch.where(vt["has_ego_pixels"], per_pair, torch.full_like(per_pair, float("nan")))
    return per_pair.tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run")
    p.add_argument("step", type=int, help="checkpoint passes step, 0 = newest")
    p.add_argument("pairs", type=int, help="pairs per source")
    p.add_argument("sources", nargs="*", default=[])
    p.add_argument("--fine-along", type=int, default=None, help="samples of the second pass of the sweep head")
    p.add_argument("--fine-reach", type=float, default=None, help="half-window of the second pass in hypothesis spacings")
    p.add_argument("--fine-prior", type=float, default=None, help="weight of the second pass's prior on the first estimate")
    args = p.parse_args()
    run, want, n, names = args.run, args.step, args.pairs, (args.sources or ["megadepth"])
    ckpt = osp.join(run, f"checkpoint_step{want:07d}.pt") if want else sorted(glob.glob(osp.join(run, "checkpoint_step*.pt")))[-1]
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = state["args"]
    torch.cuda.set_per_process_memory_fraction(6.0 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    fine_along = a.get("fine_along", 0) if args.fine_along is None else args.fine_along
    fine_reach = a.get("fine_reach", 1.5) if args.fine_reach is None else args.fine_reach
    fine_prior = a.get("fine_prior", 2.0) if args.fine_prior is None else args.fine_prior
    model = EpiHDec(a["arch"], coarse_layers=a["coarse_layers"], num_ray_bins=a.get("ray_bins", 16), pretrained=False,
                    unfreeze_dino_blocks=a["unfreeze_dino_blocks"], weights_dir=a["weights_dir"], flow_mode=a.get("flow_mode", "soft"),
                    learn_scale=a.get("learn_scale", False), sweep_detach=a.get("sweep_detach", "none"),
                    readout=a.get("readout", "cross"), token_detach=a.get("token_detach", False),
                    fine_along=fine_along, fine_reach=fine_reach, fine_prior=fine_prior).cuda().eval()
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if missing or unexpected:
        print(f"{len(missing)} parameters are not in the checkpoint (at their init): {missing[:4]}{' ...' if len(missing) > 4 else ''}"
              f"{f'; unexpected: {unexpected[:4]}' if unexpected else ''}", flush=True)
    print(f"checkpoint {osp.basename(ckpt)}: {state['step']} passes | readout {a.get('readout', 'cross')} | solver {model.solver_steps} steps, "
          f"{model.solver_inlier_px:g} px, {model.solver_samples} sampled sets, polish {model.solver_polish_steps} steps"
          f"{f' | second pass {fine_along} samples over +-{fine_reach:g} spacings, prior {fine_prior:g}' if fine_along else ''}",
          flush=True)
    print("source | pairs | coarse within 16 px / 32 px | mean row prob. of hits / misses | rot: token / own matches / GT matches | "
          "dir: token / own | EPE px mean: own / GT geometry | EPE px median per pair: own / GT | ray acc: own / GT", flush=True)
    med = lambda v: float(np.nanmedian(v))
    for name in names:
        dataset = D.build_datasets([SPECS[name]], (a["height"], a["width"]), None)[0]
        rows = []
        variant = {r[0]: {"rot": [], "dir": [], "epe": []} for r in RUNS}
        offset = []
        for index, batch in enumerate(DataLoader(dataset, batch_size=2, shuffle=False, num_workers=2)):
            if 2 * index >= n:
                break
            batch = {k: v.cuda() for k, v in batch.items()}
            vt = make_targets(batch)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                call = lambda **kw: model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"],
                                          valid_a=batch["valid0"], valid_b=batch["valid1"], **kw)
                vo = call()
                teacher = torch.where(vt["cell_valid"][..., None], vt["target_cells"], vt["cells"])
                vot = call(teacher_target=teacher, teacher_valid=vt["cell_valid"])
                own = vo["coarse_pts"] + vo["coarse_flow"]
                gen = torch.Generator(device="cuda").manual_seed(7)
                iid = 3.5 * torch.randn(teacher.shape[0], teacher.shape[1], 2, device="cuda", generator=gen)
                feed = {"own": {}, "own_valid": {"teacher_target": own, "teacher_valid": vt["cell_valid"]},
                        "gt": {"teacher_target": teacher, "teacher_valid": vt["cell_valid"]},
                        "iid": {"teacher_target": teacher + iid, "teacher_valid": vt["cell_valid"]}}
                outputs, saved = {}, {k: getattr(model, k) for k in SOLVER_ATTRIBUTES}
                for label, attributes, kind in RUNS:
                    for k, v in saved.items():
                        setattr(model, k, v)
                    for k, v in attributes.items():
                        setattr(model, k, v)
                    outputs[label] = call(**feed[kind])
                for k, v in saved.items():
                    setattr(model, k, v)
            keep = vt["valid_pose"] > 0.5
            base = keep & (torch.linalg.vector_norm(vt["t"], dim=1) > 0.02)
            arg = vo["coarse_similarity"].argmax(dim=2)
            err_c = torch.linalg.vector_norm(torch.gather(vo["coarse_pts"], 1, arg[..., None].expand(-1, -1, 2)) - vt["ego_target_cells"], dim=-1)
            cv = vt["cell_valid"].float()
            hit16, hit32 = ((err_c < 16.0).float() * cv), ((err_c < 32.0).float() * cv)
            miss = cv * (err_c >= 16.0).float()
            prob = vo["coarse_match"]
            delta = own - vt["target_cells"]                                   # signed read-off error of the own matches
            epe_own, epe_gt = epe_of(vo, vt), epe_of(vot, vt)
            first = (epe_of(vo, vt, "flow_ego_coarse"), epe_of(vot, vt, "flow_ego_coarse")) if "flow_ego_coarse" in vo else None
            for b in range(keep.shape[0]):
                if not keep[b]:
                    continue
                one = lambda t: t[b:b + 1]
                r = dict(c16=hit16[b].sum().item(), c32=hit32[b].sum().item(), cells=cv[b].sum().item(),
                         p_hit=(prob[b] * hit16[b]).sum().item() / max(1.0, hit16[b].sum().item()),
                         p_miss=(prob[b] * miss[b]).sum().item() / max(1.0, miss[b].sum().item()),
                         rot_tok=G.rotation_error_deg(one(vt["R"]), one(vo["R_init"])).item(),
                         rot_own=G.rotation_error_deg(one(vt["R"]), one(vo["rotation"])).item(),
                         rot_gt=G.rotation_error_deg(one(vt["R"]), one(vot["rotation"])).item(),
                         dir_tok=angle(one(vo["u_init"]), one(vt["t"])).item() if base[b] else np.nan,
                         dir_own=angle(one(vo["translation"]), one(vt["t"])).item() if base[b] else np.nan,
                         epe=epe_own[b], epe_gt=epe_gt[b], ray=ray_accuracy(vo, vt), ray_gt=ray_accuracy(vot, vt), first=first)
                rows.append(r)
                if cv[b].sum() > 0:
                    sel = (cv[b] > 0.5) & (err_c[b] < 16.0)
                    offset.append((delta[b, sel, 0].mean().item(), delta[b, sel, 1].mean().item(), delta[b, sel].square().sum(-1).mean().sqrt().item(),
                                   delta[b, cv[b] > 0.5].square().sum(-1).sqrt().median().item(), float(cv[b].mean())))
                for label, _, _ in RUNS:
                    out = outputs[label]
                    variant[label]["rot"].append(G.rotation_error_deg(one(vt["R"]), one(out["rotation"])).item())
                    variant[label]["dir"].append(angle(one(out["translation"]), one(vt["t"])).item() if base[b] else np.nan)
                    variant[label]["epe"].append(epe_of(out, vt)[b])
                if len(rows) <= 3:
                    print(f"   {name} pair {len(rows) - 1}: rot token {r['rot_tok']:5.1f} / own {r['rot_own']:5.1f} / GT {r['rot_gt']:4.1f} deg | "
                          f"EPE {r['epe']:6.1f} px (GT geometry {r['epe_gt']:5.1f}) | coarse16 {100 * r['c16'] / max(1.0, r['cells']):.0f} %", flush=True)
        if not rows:
            print(f"{name}: no pair with a valid pose", flush=True)
            continue
        c = max(1.0, sum(r["cells"] for r in rows))
        print(f"{name:9s} | {len(rows):3d} | {100 * sum(r['c16'] for r in rows) / c:5.1f} % / {100 * sum(r['c32'] for r in rows) / c:5.1f} % | "
              f"{np.mean([r['p_hit'] for r in rows]):.2f} / {np.mean([r['p_miss'] for r in rows]):.2f} | "
              f"{med([r['rot_tok'] for r in rows]):5.1f} / {med([r['rot_own'] for r in rows]):5.1f} / {med([r['rot_gt'] for r in rows]):5.1f} deg | "
              f"{med([r['dir_tok'] for r in rows]):5.1f} / {med([r['dir_own'] for r in rows]):5.1f} deg | "
              f"{np.nanmean([r['epe'] for r in rows]):6.1f} / {np.nanmean([r['epe_gt'] for r in rows]):5.1f} px | "
              f"{med([r['epe'] for r in rows]):6.1f} / {med([r['epe_gt'] for r in rows]):5.1f} px | "
              f"{sum(r['ray'][0] for r in rows) / max(1.0, sum(r['ray'][1] for r in rows)):.3f} / "
              f"{sum(r['ray_gt'][0] for r in rows) / max(1.0, sum(r['ray_gt'][1] for r in rows)):.3f}", flush=True)
        if offset:
            o = np.array(offset)
            print(f"          own matches on the covisible cells: signed read-off error of the hits mean dx {o[:, 0].mean():+.2f}, dy {o[:, 1].mean():+.2f} px, "
                  f"rms {o[:, 2].mean():.2f} px | median error of every covisible cell {np.median(o[:, 3]):.1f} px | covisible share of the cells "
                  f"{100 * o[:, 4].mean():.0f} %", flush=True)
        if all(r.get("first") is not None for r in rows):
            fo, fg = [r["first"][0] for r in rows], [r["first"][1] for r in rows]
            print(f"          sweep head, first pass -> second pass: EPE under the own geometry mean {np.nanmean(fo):6.1f} -> "
                  f"{np.nanmean([r['epe'] for r in rows]):6.1f} px, median per pair {np.nanmedian(fo):6.1f} -> {np.nanmedian([r['epe'] for r in rows]):6.1f} px"
                  f" | under GT geometry mean {np.nanmean(fg):6.1f} -> {np.nanmean([r['epe_gt'] for r in rows]):6.1f} px, median "
                  f"{np.nanmedian(fg):6.1f} -> {np.nanmedian([r['epe_gt'] for r in rows]):6.1f} px", flush=True)
        for label, _, _ in RUNS:
            v, rot = variant[label], np.array(variant[label]["rot"])
            print(f"          {label:42s}: rotation median {np.median(rot):5.2f} deg, within 1 / 2 / 5 deg {int((rot < 1).sum())} / {int((rot < 2).sum())} / "
                  f"{int((rot < 5).sum())} of {len(rot)} | direction median {np.nanmedian(v['dir']):6.1f} deg | "
                  f"EPE mean {np.nanmean(v['epe']):6.1f} px, median per pair {np.nanmedian(v['epe']):6.1f} px", flush=True)


if __name__ == "__main__":
    main()
