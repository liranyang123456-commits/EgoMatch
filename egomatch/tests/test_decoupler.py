"""Tests of EpiHDec and of its matching-native geometry (run: python egomatch/tests/test_decoupler.py [--measure]).

DINOv2 weights are taken from ``$EGOMATCH_WEIGHTS_DIR`` if it holds ``dinov2_vits14_pretrain.pth`` (loaded with
``weights_only=True``); otherwise the ViT is randomly initialized, which is enough for everything tested here.
"""
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from egomatch import geometry as G  # noqa: E402
from egomatch.conditioning import sample_flow  # noqa: E402
from egomatch.decoupler import EpipolarParallaxHead, EpiHDec, SubCellRefine, count_parameters  # noqa: E402
from egomatch.losses import decoupler_losses, make_targets  # noqa: E402
from egomatch.synthetic import synthetic_batch  # noqa: E402

WEIGHTS = os.environ.get("EGOMATCH_WEIGHTS_DIR")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _rotx(a):
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([torch.ones_like(c), torch.zeros_like(c), torch.zeros_like(c), torch.zeros_like(c), c, -s,
                        torch.zeros_like(c), s, c], -1).view(-1, 3, 3)


def _roty(a):
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([c, torch.zeros_like(c), s, torch.zeros_like(c), torch.ones_like(c), torch.zeros_like(c),
                        -s, torch.zeros_like(c), c], -1).view(-1, 3, 3)


def _synthetic_matches(device, batch=2, n=400, seed=0):
    """Noisy pixel matches of a wide-baseline pair; returns everything needed by the pose solvers."""
    torch.manual_seed(seed)
    K = torch.tensor([[520.0, 0, 319.5], [0, 515.0, 255.5], [0, 0, 1.0]], device=device)[None].expand(batch, -1, -1)
    R_gt = _roty(torch.tensor([-0.08, 0.22], device=device)) @ _rotx(torch.tensor([0.12, -0.35], device=device))
    u_gt = F.normalize(torch.tensor([[0.8, -0.3, 0.2], [-0.5, 0.6, 0.3]], device=device), dim=-1)
    depth = 1.5 + 2.5 * torch.rand(batch, n, device=device)
    x0 = torch.stack([(torch.rand(batch, n, device=device) * 640 - 320) / 520,
                      (torch.rand(batch, n, device=device) * 512 - 256) / 515, torch.ones(batch, n, device=device)], -1)
    Rx0 = torch.einsum("bij,bnj->bni", R_gt, x0)
    tau = 2.0 * depth.mean() * 0.4
    X1 = Rx0 * depth[..., None] + u_gt[:, None, :] * tau
    f, c = torch.tensor([520.0, 515.0], device=device), torch.tensor([319.5, 255.5], device=device)
    p0 = x0[..., :2] * f + c
    p1 = X1[..., :2] / X1[..., 2:] * f + c
    rho = (tau / depth) / Rx0[..., 2]                 # parallax in the units of epipolar_ray_targets (Z_inf = 1)
    return K, R_gt, u_gt, p0, p1, rho


def test_roll_definition_and_ray_formula():
    device = DEVICE
    # Pure roll about the optical axis -> exactly that angle (square pixels); an in-plane-axis rotation -> ~0.
    K = torch.tensor([[520.0, 0, 319.5], [0, 520.0, 255.5], [0, 0, 1.0]], device=device)[None].expand(3, -1, -1)
    R = G.rot_z(torch.tensor([30.0, -75.0, 0.0], device=device))
    roll = G.roll_deg_of_rotation(R, K, 512, 640)
    assert torch.allclose(roll, torch.tensor([30.0, -75.0, 0.0], device=device), atol=1e-3), roll
    tilt = _rotx(torch.tensor([0.2], device=device))
    assert abs(G.roll_deg_of_rotation(tilt, K[:1], 512, 640).item()) < 1.0
    # The epipolar ray of a pixel passes exactly through its true correspondence for the true parallax.
    K, R_gt, u_gt, p0, p1, rho = _synthetic_matches(device)
    H_inf = K @ R_gt @ torch.linalg.inv(K)
    e_b = torch.einsum("bij,bj->bi", K, u_gt)
    q, valid = G.epipolar_ray_targets(p0, H_inf, e_b, rho[:, None, :])
    assert valid.all() and (q[:, 0] - p1).norm(dim=-1).max() < 1e-3
    # Shared parallax values (B, M) give the same points as per-pixel ones.
    q2, _ = G.epipolar_ray_targets(p0[:1, :1], H_inf[:1], e_b[:1], rho[:1, :1])
    assert (q2[:, 0, 0] - p1[:1, 0]).norm(dim=-1) < 1e-3
    print("PASS test_roll_definition_and_ray_formula")


def test_multiseed_pose_recovers_ground_truth():
    device = DEVICE
    K, R_gt, u_gt, p0, p1, _ = _synthetic_matches(device)
    p1_noisy = p1 + 0.02 * torch.randn_like(p1)                     # ~10 px outliers-free noise
    eye = torch.eye(3, device=device)
    B = p0.shape[0]
    # Seeds deliberately contain neither the true rotation nor the true direction.
    R_seeds = eye[None].expand(B, 2, -1, -1)
    u_seeds = torch.stack([eye[i][None].expand(B, -1) for i in range(3)] + [-eye[i][None].expand(B, -1) for i in range(3)], 1)
    n_r, n_u = R_seeds.shape[1], u_seeds.shape[1]
    R, u, E, Fm, stats, _ = G.estimate_relative_pose(
        p0, p1_noisy, torch.ones(B, p0.shape[1], device=device), K, K,
        R_seeds[:, :, None].expand(B, n_r, n_u, 3, 3).reshape(B, -1, 3, 3),
        u_seeds[:, None, :].expand(B, n_r, n_u, 3).reshape(B, -1, 3), iters=8)
    rot = G.rotation_error_deg(R_gt, R)
    dir_err = torch.rad2deg(torch.arccos(F.cosine_similarity(u_gt, u, dim=1).clamp(-1, 1)))
    assert (rot < 0.5).all(), rot                     # cheirality fixes the sign that the Sampson error cannot see
    assert (dir_err < 0.5).all(), dir_err
    assert (stats["inlier_ratio"] > 0.9).all(), stats["inlier_ratio"]
    assert G.sampson_distance(Fm, p0, p1).abs().max() < 1.5
    print(f"PASS test_multiseed_pose_recovers_ground_truth (rot {rot.tolist()} deg, dir {dir_err.tolist()} deg)")


def test_plane_scene_ground_truth_is_consistent():
    device = DEVICE
    batch = synthetic_batch(2, 128, 160, device, seed=3)
    t = make_targets(batch)
    cells8 = G.cell_centers(16, 20, 8, device).flatten(0, 1)[None].expand(2, -1, -1)
    flow_cells = sample_flow(t["ego_flow"], cells8, (128, 160))
    flow_plane = G.transform_pts(batch["H_plane"], cells8) - cells8
    valid = t["cell_valid8"]
    err = (flow_cells - flow_plane).norm(dim=-1)[valid]
    assert err.max() < 1e-3, err.max()                # pose + depth reproduce the plane homography exactly
    assert t["valid_observed"].float().mean() > 0.5   # the depth consistency test accepts the rendered plane
    print("PASS test_plane_scene_ground_truth_is_consistent")


def _model(device):
    weights = WEIGHTS
    if weights is None and Path("J:/ego_feature_matching/weights/dinov2_vits14").is_dir():
        weights = "J:/ego_feature_matching/weights/dinov2_vits14"
    return EpiHDec("dinov2_s", pretrained=weights is not None, unfreeze_dino_blocks=2, weights_dir=weights).to(device)


def test_forward_shapes_and_finite():
    device = DEVICE
    model = _model(device).eval()
    B, H, W = 2, 128, 160
    batch = synthetic_batch(B, H, W, device, seed=5)
    with torch.no_grad():
        out = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"],
                    valid_a=batch["valid0"], valid_b=batch["valid1"])
    h16, w16, h8, w8 = H // 16, W // 16, H // 8, W // 8
    expected = {
        "H": (B, 3, 3), "H_confidence": (B,), "H_variance8": (B, h8, w8), "H_inf": (B, 3, 3),
        "rotation": (B, 3, 3), "translation": (B, 3), "E": (B, 3, 3), "F": (B, 3, 3), "pose_cov5": (B, 5, 5),
        "roll_logits": (B, 72), "flow_ego": (B, 2, H, W), "flow_residual": (B, 2, H, W), "flow_h": (B, 2, H, W),
        "log_var_perp": (B, 1, H, W), "log_var_para": (B, 1, H, W), "visibility": (B, 1, H, W), "static": (B, 1, H, W),
        "ray_probs": (B, 17, h8, w8), "ray_targets": (B, 17, h8 * w8, 2), "ray_valid": (B, 17, h8 * w8),
        "canonical_feat8_b": (B, 128, h8, w8), "coarse_similarity": (B, h16 * w16, h16 * w16),
    }
    for key, shape in expected.items():
        assert tuple(out[key].shape) == shape, (key, tuple(out[key].shape), shape)
        assert torch.isfinite(out[key]).all(), key
    R = out["rotation"]
    assert torch.allclose(R.transpose(-1, -2) @ R, torch.eye(3, device=device).expand_as(R), atol=1e-4)
    assert torch.allclose(out["translation"].norm(dim=-1), torch.ones(B, device=device), atol=1e-5)
    assert torch.allclose(out["ray_probs"].sum(dim=1), torch.ones(B, h8, w8, device=device), atol=1e-4)
    assert (out["ray_valid"][:, 0]).all()                              # the plane anchor hypothesis always exists
    roll, conf = model.roll(out)
    assert ((roll > -180) & (roll <= 180)).all() and ((conf >= 0) & (conf <= 1.001)).all()
    gate = model.gate(out)
    assert gate.shape == (B,) and ((gate >= 0) & (gate <= 1)).all()
    # Teacher targets = exact plane correspondences: the dominant homography is exact and the epipolar geometry is
    # consistent with every match.  (A plane seen by two cameras leaves the 5-DoF pose ambiguous up to the twisted
    # family; cheirality keeps the solver near the physical solution, the homography stays authoritative.)
    t = make_targets(batch)
    with torch.no_grad():
        out_t = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"],
                      valid_a=batch["valid0"], valid_b=batch["valid1"], teacher_target=t["target_cells"],
                      teacher_valid=t["cell_valid"])
    rot = G.rotation_error_deg(t["R"], out_t["rotation"])
    assert (rot < 5.0).all(), rot
    samp = G.sampson_distance(out_t["F"], t["cells"], t["target_cells"]).abs()
    assert samp[t["cell_valid"]].max() < 8.0, samp.max()       # < one 1/16 cell after 4 LM iterations
    herr = (G.transform_pts(out_t["H"], t["cells"]) - t["target_cells"]).norm(dim=-1)
    assert herr[t["cell_valid"]].max() < 0.5, herr.max()
    assert (out_t["H_confidence"] > 0.9).all()
    print(f"PASS test_forward_shapes_and_finite ({count_parameters(model)}; teacher-target rotation error {rot.tolist()} deg)")


def test_training_step_finite_gradients():
    device = DEVICE
    model = _model(device).train()
    batch = synthetic_batch(2, 128, 160, device, seed=11)
    t = make_targets(batch)
    # the first training steps: the solvers see the true correspondences (with the untrained matcher's own matches no
    # true target need lie within reach of a ray hypothesis, and the ray loss is then legitimately empty)
    out = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"],
                valid_a=batch["valid0"], valid_b=batch["valid1"],
                teacher_target=t["target_cells"], teacher_valid=t["cell_valid"])
    losses = decoupler_losses(out, t)
    losses["total"].backward()
    for name in ["encoder.local_stem", "encoder.fuse16", "encoder.dino", "coarse", "parallax"]:
        module = model.get_submodule(name)
        grads = [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
        assert grads, f"no gradients reached {name}"
        assert all(torch.isfinite(g).all() for g in grads), name
        assert max(g.abs().max().item() for g in grads) < 1e4, name
    assert all(torch.isfinite(v) for v in losses["parts"].values())
    assert losses["parts"]["coarse"] > 0 and losses["parts"]["ray"] > 0 and losses["parts"]["roll"] > 0
    print("PASS test_training_step_finite_gradients")


def test_matcher_flags_and_sweep_detach():
    """``flow_mode`` / ``learn_scale`` change the forward pass of the coarse matcher only (a checkpoint loads into a model
    built with the same flags; ``argmax`` reads a usable flow off a flat similarity where ``soft`` points to the image
    centre); ``sweep_detach`` decides whether the sweep head's losses reach the matcher."""
    device = DEVICE
    batch = synthetic_batch(2, 128, 160, device, seed=13)
    kwargs = dict(pretrained=WEIGHTS is not None, unfreeze_dino_blocks=2, weights_dir=WEIGHTS)

    def forward(model):
        return model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"],
                     valid_a=batch["valid0"], valid_b=batch["valid1"])

    def centre_distance(out):
        target = out["coarse_pts"] + out["coarse_flow"]                     # (B, L, 2) the cell each cell of A is read to
        return (target - target.mean(dim=1, keepdim=True)).norm(dim=-1).mean().item()

    plain = EpiHDec("dinov2_s", **kwargs).to(device).train()
    state = plain.state_dict()
    out_soft = forward(plain)
    argmax = EpiHDec("dinov2_s", flow_mode="argmax", **kwargs).to(device).train()
    argmax.load_state_dict(state)                                           # same parameters, other reading of the similarity
    out_arg = forward(argmax)
    assert torch.allclose(out_arg["coarse_similarity"], out_soft["coarse_similarity"], atol=1e-5)
    assert centre_distance(out_arg) > 4.0 * centre_distance(out_soft), (centre_distance(out_arg), centre_distance(out_soft))
    block = out_arg["coarse_pts"].view(2, 8, 10, 2)
    idx = out_arg["coarse_similarity"].argmax(dim=2)
    centre = block[torch.arange(2, device=device)[:, None], idx // 10, idx % 10]        # the cell the similarity points to
    target = out_arg["coarse_pts"] + out_arg["coarse_flow"]
    assert ((target - centre).norm(dim=-1).max() < 2.9 * 16.0).item(), (target - centre).norm(dim=-1).max()   # its 3x3 neighbourhood
    scaled = EpiHDec("dinov2_s", learn_scale=True, **kwargs).to(device).train()
    try:
        scaled.load_state_dict(state)
        raise AssertionError("a checkpoint without logit_scale must not load into a model with a learned temperature")
    except RuntimeError:
        pass
    assert torch.allclose(scaled.coarse.logit_scale.exp(), torch.tensor(1.0 / 0.1, device=device), atol=1e-6)

    t = make_targets(batch)
    for mode, reaches in (("none", True), ("context", True), ("all", False)):
        model = EpiHDec("dinov2_s", sweep_detach=mode, **kwargs).to(device).train()
        model.load_state_dict(state)
        forward(model)["flow_ego"].square().mean().backward()                # a sweep-head loss
        assert (model.coarse.proj.weight.grad is not None) == reaches, (mode, "sweep loss")
        model.zero_grad(set_to_none=True)
        decoupler_losses(forward(model), t, detach_parts=False)["parts"]["coarse"].backward()   # the matching loss always trains the matcher
        assert model.coarse.proj.weight.grad is not None and model.coarse.geo_head.weight.grad is None, mode
    try:
        EpiHDec("dinov2_s", sweep_detach="everything", **kwargs)
        raise AssertionError("an unknown sweep_detach must be refused")
    except ValueError:
        pass

    from train.train_decoupler import parameter_groups
    names = {id(p): n for n, p in plain.named_parameters()}

    def lrs_of(new_lr):
        return {names[id(p)]: g["lr"] for g in parameter_groups(plain, 2e-4, 0.1, 0.01, new_lr) for p in g["params"]}

    lrs = lrs_of(1e-3)
    assert len(lrs) == sum(1 for p in plain.parameters() if p.requires_grad)       # every trainable parameter, once
    assert any(n.startswith("encoder.dino.") for n in lrs) and all(lr == 2e-5 for n, lr in lrs.items() if n.startswith("encoder.dino."))
    assert all(lr == 1e-3 for n, lr in lrs.items() if not n.startswith("encoder.dino."))
    assert all(lr == 2e-4 for n, lr in lrs_of(None).items() if not n.startswith("encoder.dino."))
    print(f"PASS test_matcher_flags_and_sweep_detach (spread of the read-off cells: soft {centre_distance(out_soft):.1f} px, argmax {centre_distance(out_arg):.1f} px)")


def test_self_readout():
    """``readout="self"``: the similarity is read off tokens that never saw the other image and never attend the padding
    of the canvas, the inter-view blocks and the geometry token follow the read-off; ``cross`` (the first design) keeps
    its parameters, so its checkpoints load.  With the inter-view attention before the read-off the matcher could copy
    the other image at the same relative position and learned "the target is where the query is" instead of matching."""
    device = DEVICE
    batch = synthetic_batch(2, 128, 160, device, seed=7)
    kwargs = dict(pretrained=WEIGHTS is not None, unfreeze_dino_blocks=2, weights_dir=WEIGHTS)
    legacy = EpiHDec("dinov2_s", **kwargs)
    assert legacy.coarse.readout == "cross" and len(legacy.coarse.self_blocks) == 0 and len(legacy.coarse.blocks) == 4
    assert not any(n.startswith(("coarse.self_blocks", "coarse.norm_ctx")) for n, _ in legacy.named_parameters())
    model = EpiHDec("dinov2_s", readout="self", **kwargs).to(device).train()
    assert len(model.coarse.self_blocks) == 2 and len(model.coarse.blocks) == 2
    try:
        model.load_state_dict(legacy.state_dict())
        raise AssertionError("the first design's parameters must not load into the content-only read-off")
    except RuntimeError:
        pass
    try:
        EpiHDec("dinov2_s", readout="both", **kwargs)
        raise AssertionError("an unknown readout must be refused")
    except ValueError:
        pass

    H, W = batch["image0"].shape[-2:]
    valid_a, valid_b = torch.ones(2, 1, H, W, device=device), torch.ones(2, 1, H, W, device=device)
    valid_a[..., :, W - 48:] = 0.0                                   # a padded canvas: 3 columns of cells, 2 rows
    valid_b[..., H - 32:, :] = 0.0
    out = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"], valid_a=valid_a, valid_b=valid_b)
    assert set(out) >= {"coarse_similarity", "flow_ego", "roll_logits"}
    with torch.no_grad():
        (f4a, f4b), (f8a, f8b), (f16a, f16b) = model.encoder(batch["image0"], batch["image1"])
        va = F.avg_pool2d(valid_a.float(), 16)[:, 0]
        vb = F.avg_pool2d(valid_b.float(), 16)[:, 0]
        h, w = f16a.shape[-2:]

        def descriptors(model, feat, valid):                    # the read-off path of one image on its own
            from egomatch.decoupler import rope_2d_freqs
            x = model.coarse.proj(feat).flatten(2).transpose(1, 2)
            cos, sin = rope_2d_freqs(h, w, model.coarse.dim // model.coarse.heads, x.device, x.dtype)
            for blk in model.coarse.self_blocks:
                x = blk(x, valid.flatten(1) > 0.5, cos, sin)
            return F.normalize(model.coarse.norm(x), dim=-1)

        sim = torch.einsum("blc,bsc->bls", descriptors(model, f16a, va), descriptors(model, f16b, vb)) / model.coarse.temperature
        allow = (va.flatten(1) > 0.5)[:, :, None] & (vb.flatten(1) > 0.5)[:, None, :]
        assert torch.allclose(out["coarse_similarity"][allow], sim[allow], atol=2e-4)
        assert (out["coarse_similarity"][~allow] < -1e3).all()
        # the padding is not content: changing its features leaves every real cell's similarity row unchanged
        pad_a = va[:, None].expand_as(f16a) < 0.5
        pad_b = vb[:, None].expand_as(f16b) < 0.5
        assert pad_a.any() and pad_b.any(), "the synthetic pair needs padding on its canvas"
        noisy_a, noisy_b = f16a.clone(), f16b.clone()
        noisy_a[pad_a] = 50.0 * torch.randn_like(noisy_a[pad_a])
        noisy_b[pad_b] = 50.0 * torch.randn_like(noisy_b[pad_b])
        other = model.coarse(noisy_a, noisy_b, valid_a=va, valid_b=vb)["similarity"]
        real = (va.flatten(1) > 0.5)[:, :, None] & (vb.flatten(1) > 0.5)[:, None, :]
        assert torch.allclose(out["coarse_similarity"][real], other[real], atol=1e-4)
        # in the first design the padding was attended like content
        old = legacy.to(device).train()
        base = old.coarse(f16a, f16b, valid_a=va, valid_b=vb)["similarity"]
        changed = old.coarse(noisy_a, noisy_b, valid_a=va, valid_b=vb)["similarity"]
        assert not torch.allclose(base[real], changed[real], atol=1e-2)
    model.zero_grad(set_to_none=True)
    decoupler_losses(out, make_targets(batch), detach_parts=False)["parts"]["coarse"].backward()
    assert model.coarse.self_blocks[0].sa.q_proj.weight.grad is not None
    assert model.coarse.blocks[0].ca.q_proj.weight.grad is None        # the inter-view blocks follow the read-off
    print("PASS test_self_readout")


def test_local_readout():
    """``readout="local"``: the similarity is the cosine of a convolution head's descriptors -- no attention, no position;
    the matching loss trains that head only; the inter-view blocks follow the read-off."""
    device = DEVICE
    batch = synthetic_batch(2, 128, 160, device, seed=11)
    model = EpiHDec("dinov2_s", readout="local", pretrained=WEIGHTS is not None, unfreeze_dino_blocks=2, weights_dir=WEIGHTS).to(device).train()
    assert len(model.coarse.self_blocks) == 0 and len(model.coarse.blocks) == 4 and model.coarse.local_head is not None
    out = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"], valid_a=batch["valid0"], valid_b=batch["valid1"])
    with torch.no_grad():
        (f4a, f4b), (f8a, f8b), (f16a, f16b) = model.encoder(batch["image0"], batch["image1"])

        def descriptors(feat):
            d = model.coarse.local_head(model.coarse.proj_local(feat)).flatten(2).transpose(1, 2)
            return F.normalize(model.coarse.norm(d), dim=-1)

        sim = torch.einsum("blc,bsc->bls", descriptors(f16a), descriptors(f16b)) / model.coarse.temperature
        rows = F.avg_pool2d(batch["valid0"][:, None].float(), 16)[:, 0].flatten(1) > 0.5
        cols = F.avg_pool2d(batch["valid1"][:, None].float(), 16)[:, 0].flatten(1) > 0.5
        real = rows[:, :, None] & cols[:, None, :]
        assert torch.allclose(out["coarse_similarity"][real], sim[real], atol=2e-4)
    model.zero_grad(set_to_none=True)
    decoupler_losses(out, make_targets(batch), detach_parts=False)["parts"]["coarse"].backward()
    assert model.coarse.local_head[0].weight.grad is not None and model.coarse.proj_local.weight.grad is not None
    assert model.coarse.blocks[0].ca.q_proj.weight.grad is None and model.coarse.proj.weight.grad is None
    print("PASS test_local_readout")


def test_pair_mean_counts_every_pair_once():
    """``pair_mean``: the mean per sample over its valid entries, then over the samples that have one -- a pair with a
    hundred valid cells counts as much as one with two; invalid NaN / inf entries are ignored.  With ``reduction="pair"``
    the per-cell losses of a one-pair batch are those of ``"cell"``."""
    from egomatch.losses import masked_mean, pair_mean
    values = torch.tensor([[[[100.0, 100.0], [100.0, 100.0]]], [[[2.0, float("nan")], [float("inf"), 7.0]]]])
    valid = torch.tensor([[[[1, 1], [1, 1]]], [[[1, 0], [0, 1]]]])
    assert abs(pair_mean(values, valid).item() - (100.0 + 4.5) / 2) < 1e-5
    assert abs(masked_mean(values, valid).item() - (400.0 + 9.0) / 6) < 1e-5
    none = valid.clone()
    none[1] = 0
    assert pair_mean(values, none).item() == 100.0                          # the second pair has no valid cell
    batch = synthetic_batch(1, 128, 160, DEVICE, seed=3)
    model = EpiHDec("dinov2_s", pretrained=WEIGHTS is not None, unfreeze_dino_blocks=2, weights_dir=WEIGHTS, readout="self").to(DEVICE).train()
    out = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"], valid_a=batch["valid0"], valid_b=batch["valid1"])
    t = make_targets(batch)
    per_pair, per_cell = (decoupler_losses(out, t, reduction=r)["parts"] for r in ("pair", "cell"))
    for key in ("ego", "observed", "variance", "coarse", "ray"):
        assert torch.allclose(per_pair[key], per_cell[key], atol=1e-5), key
    print("PASS test_pair_mean_counts_every_pair_once")


def test_coarse_loss_skips_cells_that_stay_put():
    """``min_motion_cells``: a cell whose true target lies closer than that to the query gets no coarse loss -- raising its
    own-cell logit moves the loss of a far cell not at all and that of a near cell a lot; 0 keeps every valid cell."""
    from egomatch.losses import _coarse_matching_loss
    from egomatch.geometry import cell_centers
    stride = 16
    pts_b = cell_centers(6, 8, stride, torch.device("cpu")).flatten(0, 1)[None]   # (1, 48, 2) as the training passes it
    target = pts_b.clone()
    target[0, 0] = pts_b[0, 4]                                                 # cell 0 -> cell 4: exactly 4 cells away, kept
    target[0, 1] = pts_b[0, 0]                                                 # cell 1 -> cell 0: one cell away, dropped
    valid = torch.zeros(1, 48)
    valid[0, :2] = 1
    base = torch.zeros(1, 48, 48)
    raised = base.clone()
    raised[0, 1, 0] = 5.0                                                      # the answer "where the query is", sharpened
    far_only = (_coarse_matching_loss(base, target, pts_b, valid, stride, "cell", 4.0).item(),
                _coarse_matching_loss(raised, target, pts_b, valid, stride, "cell", 4.0).item())
    assert abs(far_only[0] - far_only[1]) < 1e-4, far_only                         # the Gaussian tail reaches column 0
    everything = (_coarse_matching_loss(base, target, pts_b, valid, stride, "cell").item(),
                  _coarse_matching_loss(raised, target, pts_b, valid, stride, "cell").item())
    assert everything[1] < everything[0] - 0.5, everything
    only_far = valid.clone()
    only_far[0, 1] = 0
    rival = base.clone()
    rival[0, 1, 4] = 5.0                                                      # the unsupervised near cell claims the far cell's target
    attacked = _coarse_matching_loss(rival, target, pts_b, only_far, stride, "cell", 4.0, None, "all").item()
    guarded = _coarse_matching_loss(rival, target, pts_b, only_far, stride, "cell", 4.0, None, "supervised").item()
    # with the second reference (the pixel of B that shows the same point of the original image): a cell is supervised only
    # when its target lies 4 cells and more from BOTH references
    pts48 = cell_centers(6, 8, stride, torch.device("cpu")).flatten(0, 1)[None]
    anchor = pts48.clone()
    anchor[0, 1] = pts48[0, 6]                                                  # the views shifted cell 1 five cells to the right ...
    target3 = pts48.clone()
    target3[0, 1] = pts48[0, 7]                                                 # ... its true target lies one cell next to that pixel (six from its own cell)
    target3[0, 9] = pts48[0, 42]                                                # cell 9 -> cell 42: 4 cells down, one right: moving by both references
    anchor[0, 9] = pts48[0, 11]
    valid3 = torch.zeros(1, 48)
    valid3[0, 1] = valid3[0, 9] = 1.0
    kept = torch.zeros(1, 48)
    kept[0, 9] = 1.0
    sim3 = torch.zeros(1, 48, 48)
    sim3[0, 1, 7] = 5.0                                                     # a confident, correct answer of cell 1
    both = _coarse_matching_loss(sim3, target3, pts48, valid3, stride, "cell", 4.0, anchor).item()
    assert abs(both - _coarse_matching_loss(sim3, target3, pts48, kept, stride, "cell", 4.0, anchor).item()) < 1e-5    # only cell 9
    own_only = _coarse_matching_loss(sim3, target3, pts48, valid3, stride, "cell", 4.0, None).item()
    assert own_only < both - 1.0, (own_only, both)                                                     # against the own cell alone cell 1 counts too
    plain_s = _coarse_matching_loss(base, target, pts_b, only_far, stride, "cell", 4.0, None, "supervised").item()
    assert attacked > far_only[0] + 0.3 and abs(guarded - plain_s) < 1e-4, (far_only[0], attacked, plain_s, guarded)   # only 'all' lets it compete
    assert abs(far_only[0] - _coarse_matching_loss(base, target, pts_b, only_far, stride, "cell").item()) < 1e-4
    print("PASS test_coarse_loss_skips_cells_that_stay_put")


def test_straight_roll_max_keeps_rolled_pairs_out_of_the_geometry_losses():
    """``straight_roll_max``: a pair whose relative roll reaches the limit loses its coarse, ego-flow and pose losses and keeps
    its roll loss; below the limit everything is kept, and without the option every pair counts."""
    batch = synthetic_batch(3, 128, 160, DEVICE, seed=5)
    model = _model(DEVICE).train()
    t = make_targets(batch)
    t["roll_deg"] = torch.tensor([0.0, 175.0, -200.0], device=DEVICE)                  # rolls 0, 175 and 160 degrees
    out = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"], valid_a=batch["valid0"], valid_b=batch["valid1"])
    every, straight = decoupler_losses(out, t)["parts"], decoupler_losses(out, t, straight_roll_max=15.0)["parts"]
    for key in ("coarse", "ego", "observed", "rotation_init"):
        assert straight[key].item() < every[key].item(), (key, straight[key].item(), every[key].item())
    assert abs(straight["roll"].item() - every["roll"].item()) < 1e-6
    only_rolled = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in t.items()}
    only_rolled["roll_deg"] = torch.tensor([90.0, 175.0, -200.0], device=DEVICE)         # no straight pair left
    none = decoupler_losses(out, only_rolled, straight_roll_max=15.0)["parts"]
    for key in ("coarse", "ego", "observed"):
        assert none[key].item() == 0.0, (key, none[key].item())
    print("PASS test_straight_roll_max_keeps_rolled_pairs_out_of_the_geometry_losses")


def test_token_detach_keeps_the_encoder_for_the_matching_loss():
    """``token_detach`` (read-out local): the token's heads no longer reach the encoder -- their gradients do not change
    the fusion weights -- while the training losses still do."""
    batch = synthetic_batch(1, 128, 160, DEVICE, seed=9)
    grads = {}
    for flag in (False, True):
        model = EpiHDec("dinov2_s", pretrained=WEIGHTS is not None, unfreeze_dino_blocks=2, weights_dir=WEIGHTS,
                        readout="local", token_detach=flag).to(DEVICE).train()
        fuse = next(model.encoder.fuse16.parameters())
        args = (batch["image0"], batch["image1"], batch["K0"])
        out = model(*args, K_target=batch["K1"], valid_a=batch["valid0"], valid_b=batch["valid1"])
        (out["roll_logits"].sum() + out["R_init"].sum() + out["u_init"].sum()).backward()
        heads = 0.0 if fuse.grad is None else float(fuse.grad.abs().sum())
        out = model(*args, K_target=batch["K1"], valid_a=batch["valid0"], valid_b=batch["valid1"])
        fuse.grad = None
        decoupler_losses(out, make_targets(batch), detach_parts=False, min_motion_cells=0.0)["total"].backward()
        grads[flag] = (heads, 0.0 if fuse.grad is None else float(fuse.grad.abs().sum()))
    assert grads[False][0] > 0.0 and grads[True][0] == 0.0, grads           # the heads reach the encoder only without the flag
    assert grads[False][1] > 0.0 and grads[True][1] > 0.0, grads             # the losses reach the encoder in both cases
    print("PASS test_token_detach_keeps_the_encoder_for_the_matching_loss")


def test_mixed_batch_gives_every_sample_its_own_flow():
    """A batch with one simulation pair (own flow) and one depth-only pair: the coarse target of the depth-only pair is its
    ego flow, also in the mixed batch (before 2026-12-06 the whole batch took the stored flow -- a zero placeholder for the
    depth-only pair -- so its target was its own cell)."""
    plain = synthetic_batch(1, 128, 160, DEVICE, seed=13)
    t_plain = make_targets(plain)
    mixed = {k: v.repeat(2, *([1] * (v.dim() - 1))) for k, v in plain.items()}
    mixed["has_flow"] = torch.tensor([0.0, 1.0], device=DEVICE)
    mixed["flow_obs0"] = torch.zeros_like(mixed["flow_obs0"])
    mixed["flow_obs0"][1, 0] = 3.0                                             # the second pair ships a flow of its own
    t_mixed = make_targets(mixed)
    assert torch.allclose(t_mixed["target_cells"][0], t_plain["target_cells"][0], atol=1e-4)
    from egomatch.conditioning import sample_flow
    want = t_mixed["cells"][1] + sample_flow(mixed["flow_obs0"][1:2], t_mixed["cells"][1:2], (128, 160))[0]
    assert torch.allclose(t_mixed["target_cells"][1], want, atol=1e-4)               # and the simulation pair its own flow
    assert torch.allclose(t_mixed["observed_flow"][1], mixed["flow_obs0"][1], atol=1e-5)
    assert torch.allclose(t_mixed["observed_flow"][0], t_plain["observed_flow"][0], atol=1e-4)
    print("PASS test_mixed_batch_gives_every_sample_its_own_flow")


def test_sweep_detach_all_cuts_the_eighth_features():
    """``sweep_detach="all"``: the sweep head's losses (ego flow, observed flow, variance, visibility, ray) do not reach the
    encoder's convolutional stem any more; without the flag they do."""
    batch = synthetic_batch(1, 128, 160, DEVICE, seed=17)
    reached = {}
    for mode in ("none", "all"):
        model = EpiHDec("dinov2_s", pretrained=WEIGHTS is not None, unfreeze_dino_blocks=2, weights_dir=WEIGHTS, sweep_detach=mode).to(DEVICE).train()
        out = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"], valid_a=batch["valid0"], valid_b=batch["valid1"])
        stem = next(model.encoder.local_stem.parameters())
        stem.grad = None
        sum(decoupler_losses(out, make_targets(batch), detach_parts=False)["parts"][k] for k in ("ego", "observed", "variance", "visibility", "ray")).backward()
        reached[mode] = 0.0 if stem.grad is None else float(stem.grad.abs().sum())
    assert reached["none"] > 0.0 and reached["all"] == 0.0, reached
    print("PASS test_sweep_detach_all_cuts_the_eighth_features")


def test_validate_reports_coarse_accuracy():
    """``train_decoupler.validate`` (the held-out numbers of every training log) runs on the CPU and reports the accuracy of
    the coarse matcher itself, equal to the training metric of the same pairs."""
    from train.train_decoupler import validate
    device = DEVICE
    model = _model(device).train()
    batch = synthetic_batch(2, 128, 160, device, seed=21)
    summary = validate(model, [batch, synthetic_batch(2, 128, 160, device, seed=22)], device, None, 8, 2)
    keys = {"rot_err_deg", "dir_err_deg", "roll_err_deg", "epe_ego", "gate", "ray_acc", "coarse_acc16"}
    assert keys <= set(summary) <= keys | {"rot_s0", "roll_s0", "epe_s0", "c16_s0", "far16"}, sorted(summary)       # synthetic pairs: held-out source 0
    assert 0.0 <= summary["coarse_acc16"] <= 1.0 and 0.0 <= summary["gate"] <= 1.0 and 0.0 <= summary["ray_acc"] <= 1.0
    assert all(isinstance(v, float) and (math.isfinite(v) or math.isnan(v)) for v in summary.values()), summary
    assert math.isfinite(summary["coarse_acc16"]) and math.isfinite(summary["rot_err_deg"]), summary
    model.train()
    out = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"], valid_a=batch["valid0"], valid_b=batch["valid1"])
    trained = float(decoupler_losses(out, make_targets(batch))["metrics"]["coarse_acc16"])
    single = validate(model, [batch], device, None, 8, 2)["coarse_acc16"]
    assert abs(single - trained) < 1e-6, (single, trained)
    assert validate(model, [], device, None, 8, 2)["coarse_acc16"] != validate(model, [], device, None, 8, 2)["coarse_acc16"]   # no pair: NaN, no crash
    # pairs that carry their held-out source are also reported per source (rot_s<id>, roll_s<id>, epe_s<id>)
    two = synthetic_batch(2, 128, 160, device, seed=23)
    two["source"] = torch.tensor([0.0, 1.0], device=device)
    split = validate(model, [two], device, None, 8, 2)
    assert {"rot_s0", "rot_s1", "roll_s0", "roll_s1", "epe_s0", "epe_s1"} <= set(split), sorted(split)
    assert min(split["epe_s0"], split["epe_s1"]) <= split["epe_ego"] <= max(split["epe_s0"], split["epe_s1"]), split   # pixel-weighted mean
    assert abs((split["rot_s0"] + split["rot_s1"]) / 2 - split["rot_err_deg"]) < 1e-4, split
    assert abs((split["roll_s0"] + split["roll_s1"]) / 2 - split["roll_err_deg"]) < 1e-4, split
    print(f"PASS test_validate_reports_coarse_accuracy (coarse accuracy of the untrained matcher on a synthetic pair: {100 * single:.1f} %)")


def _wave_along_x(w8: int, period: float, channels: int = 128) -> torch.Tensor:
    """(1, C, 1, w8) with (cos, sin) of ``2 pi x / period`` in the first two channels, ``x`` at the 1/8 cell centres:
    the cosine of two such descriptors is ``cos(2 pi (x - x') / period)``."""
    out = torch.zeros(1, channels, 1, w8, device=DEVICE)
    theta = 2 * math.pi * (torch.arange(w8, device=DEVICE).float() * 8.0 + 4.0) / period
    out[:, 0, 0], out[:, 1, 0] = theta.cos(), theta.sin()
    return out


def test_fine_pass_lands_between_the_hypotheses():
    """The second pass of the sweep head, untrained, puts a target between two first-pass hypotheses when the sampled
    similarities say where (no prior): descriptors whose cosine falls off as cos(2 pi dx / 480) along the row, three
    hypotheses 40 px apart with the maximum 20 px to the right of the truth -- within 8 px afterwards.  With the prior of
    the recipe the pass is the first estimate for flat similarities and moves towards the truth for peaked ones, less
    far.  The gradient of the refined targets reaches the first estimate and the descriptors of B (which the backward
    pass recomputes)."""
    head = EpipolarParallaxHead(c8=8, coarse_dim=8, num_bins=2, hidden=16, fine_along=9, fine_reach=1.5, fine_prior=0.0).to(DEVICE).eval()
    assert all(p.abs().sum() == 0 for p in head.fine_net[-1].parameters())     # at init: logits = 4 * cosine (+ prior)
    H_img, W_img = 64, 512
    h8, w8 = H_img // 8, W_img // 8
    period, x0 = 480.0, 100.0
    desc_b = _wave_along_x(w8, period).expand(1, 128, h8, w8).clone().requires_grad_(True)
    theta0 = 2 * math.pi * x0 / period
    desc_a = torch.zeros(1, 128, h8 * w8, device=DEVICE)
    desc_a[0, 0], desc_a[0, 1] = math.cos(theta0), math.sin(theta0)
    y = (torch.arange(h8, device=DEVICE).float() * 8.0 + 4.0).repeat_interleave(w8)
    truth = torch.stack([torch.full((h8 * w8,), x0, device=DEVICE), y], dim=-1)[None]
    right = torch.tensor([20.0, 0.0], device=DEVICE)
    q_all = torch.stack([truth - right, truth + right, truth + 3 * right], dim=1)          # (1, 3, N, 2)
    probs = torch.zeros(1, 3, h8 * w8, device=DEVICE)
    probs[:, 1] = 1.0
    q_ego = (truth + right).clone().requires_grad_(True)
    with torch.no_grad():
        assert ((q_ego - truth).norm(dim=-1) - 20.0).abs().max() < 1e-4                   # the first pass: 20 px off
    feat, epipole = torch.zeros(1, 16, h8, w8, device=DEVICE), torch.tensor([[1.0, 0.0, 0.0]], device=DEVICE)
    q_fine, fine = head.fine_pass(desc_b, desc_a, feat, q_all, probs, q_ego, epipole, H_img, W_img)
    assert q_fine.shape == (1, h8 * w8, 2) and fine["fine_probs"].shape == (1, 27, h8 * w8)
    assert fine["fine_targets"].shape == (1, 27, h8 * w8, 2)
    valid = fine["fine_valid"].view(1, 9, 3, h8, w8)                        # sample along the ray x row (above / on / below it)
    assert bool(valid[:, :, 1].all()) and bool(valid[:, :, :, 1:-1].all())   # on the ray always; the interior rows of cells everywhere
    assert not valid[:, :, 0, 0].any() and not valid[:, :, 2, 0].any()       # a row outside the image, and with it its mirror
    assert not valid[:, :, 2, -1].any() and not valid[:, :, 0, -1].any()
    assert torch.allclose(fine["fine_probs"].sum(dim=1), torch.ones(1, h8 * w8, device=DEVICE), atol=1e-5)
    delta = (q_fine.detach()[0] - truth[0]).view(h8, w8, 2)
    error = delta[1:-2, :, 0].abs().max().item()                           # the interior rows of cells: a descriptor map fades
    assert error < 8.0, error                                               # out over its outer 4 px, as in the first pass
    assert delta[1:-2, :, 1].abs().max().item() < 0.01                     # the rows do not move it off the ray
    q_fine.sum().backward()
    assert q_ego.grad is not None and torch.isfinite(q_ego.grad).all() and q_ego.grad.abs().max() > 0
    assert desc_b.grad is not None and torch.isfinite(desc_b.grad).all() and desc_b.grad.abs().max() > 0
    # The prior of the recipe (weight 2 per squared spacing): flat similarities leave the first estimate, peaked ones
    # move it towards the truth, less far than without the prior.
    head.fine_prior = 2.0
    with torch.no_grad():
        moved, _ = head.fine_pass(desc_b, desc_a, feat, q_all, probs, q_ego, epipole, H_img, W_img)
        flat, _ = head.fine_pass(torch.zeros_like(desc_b), desc_a, feat, q_all, probs, q_ego, epipole, H_img, W_img)
    moved_error = (moved[0, 1:-2, 0] - x0).abs().max().item()
    assert error < moved_error < 20.0, (error, moved_error)
    assert (flat - q_ego).norm(dim=-1).max().item() < 1e-3
    print(f"PASS test_fine_pass_lands_between_the_hypotheses (first pass 20.0 px off, second pass at most {error:.1f} px "
          f"without the prior, {moved_error:.1f} px with it)")


def test_subcell_refine_reads_the_offset_inside_the_cell():
    """Untrained (a soft arg-max of the sampled similarities) the sub-cell read-out moves a coarse target that lies one
    1/8 cell next to the truth onto the truth: descriptors with cosine cos(2 pi dx / 96) along x, a 5x5 window one cell
    apart.  The refined target keeps a gradient path to the coarse target and trains the descriptors."""
    refine = SubCellRefine(in_channels=4, dim=4, window=5).to(DEVICE).eval()
    with torch.no_grad():                                       # the projections pass the 4 channels through
        eye = torch.eye(4, device=DEVICE).view(4, 4, 1, 1)
        refine.proj_a.weight.copy_(eye)
        refine.proj_b.weight.copy_(eye)
    H_img, W_img = 64, 256
    period, x0, y0 = 96.0, 100.0, 32.0
    feat_b = _wave_along_x(W_img // 8, period, 4).expand(1, 4, H_img // 8, W_img // 8).contiguous().requires_grad_(True)
    feat_a = torch.zeros(1, 4, H_img // 8, W_img // 8, device=DEVICE)
    feat_a[:, 0], feat_a[:, 1] = math.cos(2 * math.pi * x0 / period), math.sin(2 * math.pi * x0 / period)
    pts_a = torch.tensor([[[x0, y0]]], device=DEVICE)
    target = (pts_a + torch.tensor([[[8.0, 0.0]]], device=DEVICE)).requires_grad_(True)
    refined, out = refine(feat_a, feat_b, pts_a, target, (H_img, W_img))
    assert refined.shape == (1, 1, 2) and out["refine_probs"].shape == (1, 25, 1)
    assert torch.allclose(out["refine_probs"].sum(dim=1), torch.ones(1, 1, device=DEVICE), atol=1e-5)
    assert int(out["refine_valid"].sum()) == 25                                 # the whole window lies in the image here
    error = abs(refined[0, 0, 0].item() - x0)
    assert error < 4.0, error
    assert abs(refined[0, 0, 1].item() - y0) < 1e-3
    refined.sum().backward()
    assert target.grad is not None and torch.isfinite(target.grad).all() and target.grad.abs().max() > 0
    assert refine.proj_b.weight.grad is not None and torch.isfinite(refine.proj_b.weight.grad).all()
    print(f"PASS test_subcell_refine_reads_the_offset_inside_the_cell (coarse target 8.0 px off, refined {error:.1f} px)")


def test_s3_heads_run_and_train():
    """The second pass and the sub-cell read-out, alone and together: the forward pass is finite, their losses are in the
    parts, their parameters get finite gradients.  Off (the default) the outputs and the losses are those of S2."""
    device = DEVICE
    for fine_along, subcell in ((9, 0), (0, 5), (9, 5)):
        model = EpiHDec("dinov2_s", pretrained=WEIGHTS is not None, unfreeze_dino_blocks=2, weights_dir=WEIGHTS, readout="local",
                        fine_along=fine_along, subcell=subcell).to(device).train()
        batch = synthetic_batch(2, 128, 160, device, seed=25)
        t = make_targets(batch)
        out = model(batch["image0"], batch["image1"], batch["K0"], K_target=batch["K1"], valid_a=batch["valid0"],
                    valid_b=batch["valid1"], teacher_target=t["target_cells"], teacher_valid=t["cell_valid"])
        losses = decoupler_losses(out, t)
        assert ("fine_probs" in out) == (fine_along > 0) and ("refine_probs" in out) == (subcell > 0)
        assert ("flow_ego_coarse" in out) == (fine_along > 0) and torch.isfinite(out["flow_ego"]).all()
        assert ("fine" in losses["parts"]) == (fine_along > 0) and ("refine" in losses["parts"]) == (subcell > 0)
        assert all(torch.isfinite(v) for v in losses["parts"].values())
        losses["total"].backward()
        for name in (["parallax.fine_net"] if fine_along else []) + (["refine"] if subcell else []):
            grads = [p.grad for p in model.get_submodule(name).parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads), name
        print(f"PASS s3 heads fine_along {fine_along}, subcell {subcell}: fine loss {losses['parts'].get('fine')}, "
              f"refine loss {losses['parts'].get('refine')}")
    plain = _model(device)
    assert plain.refine is None and plain.parallax.fine_net is None and plain.refine_detach is False


def measure_training_memory(h, w, batch, steps=3, arch="dinov2_s"):
    """Peak allocated memory and speed of real training steps (forward + losses + backward + AdamW), FP32.
    Other backbones than the one whose weights are available run with random ViT weights (memory does not depend on it)."""
    device = "cuda"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = EpiHDec(arch, pretrained=(arch == "dinov2_s" and WEIGHTS is not None), unfreeze_dino_blocks=2, weights_dir=WEIGHTS).to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    b = synthetic_batch(batch, h, w, device, seed=0)
    t = make_targets(b)
    base = torch.cuda.memory_allocated() / 2**30
    times = []
    try:
        for i in range(steps + 1):
            torch.cuda.synchronize()
            start = time.time()
            optimizer.zero_grad(set_to_none=True)
            out = model(b["image0"], b["image1"], b["K0"], K_target=b["K1"], valid_a=b["valid0"], valid_b=b["valid1"])
            losses = decoupler_losses(out, t)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            torch.cuda.synchronize()
            if i > 0:
                times.append(time.time() - start)
            del out, losses
        peak = torch.cuda.max_memory_allocated() / 2**30
        per_pair = (peak - base) / batch
        print(f"  {h}x{w} batch={batch} {arch}: resident={base:.2f} GiB peak={peak:.2f} GiB per-pair={per_pair:.3f} GiB "
              f"pairs/s={batch / (sum(times) / steps):.2f}")
        return per_pair
    except torch.cuda.OutOfMemoryError:
        print(f"  {h}x{w} batch={batch}: OOM")
        return None
    finally:
        del model, optimizer, b, t
        torch.cuda.empty_cache()


if __name__ == "__main__":
    test_roll_definition_and_ray_formula()
    test_multiseed_pose_recovers_ground_truth()
    test_plane_scene_ground_truth_is_consistent()
    test_forward_shapes_and_finite()
    test_training_step_finite_gradients()
    test_matcher_flags_and_sweep_detach()
    test_self_readout()
    test_local_readout()
    test_pair_mean_counts_every_pair_once()
    test_coarse_loss_skips_cells_that_stay_put()
    test_straight_roll_max_keeps_rolled_pairs_out_of_the_geometry_losses()
    test_token_detach_keeps_the_encoder_for_the_matching_loss()
    test_mixed_batch_gives_every_sample_its_own_flow()
    test_sweep_detach_all_cuts_the_eighth_features()
    test_validate_reports_coarse_accuracy()
    test_fine_pass_lands_between_the_hypotheses()
    test_subcell_refine_reads_the_offset_inside_the_cell()
    test_s3_heads_run_and_train()
    if "--measure" in sys.argv:
        # FP32 on this Turing GPU (no bf16): an upper bound; on A100 bf16 activations take ~60 % of this.
        measure_training_memory(256, 320, 1)
        measure_training_memory(256, 320, 2)
        measure_training_memory(384, 512, 1)
        measure_training_memory(512, 640, 1)
