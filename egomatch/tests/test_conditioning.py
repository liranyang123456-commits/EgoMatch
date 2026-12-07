"""Tests for the coordinate-space conditioning (run: python egomatch/tests/test_conditioning.py)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from egomatch.conditioning import EgoPrior, grid_points, kernel_bias, resize_flow, sample_flow, static_weight  # noqa: E402


def test_sample_flow_is_exact_on_constant_flow():
    flow = torch.full((1, 2, 64, 80), 3.0)
    flow[:, 1] = -2.0
    pts = torch.tensor([[[10.3, 5.7], [79.0, 63.0]]])
    assert torch.allclose(sample_flow(flow, pts, (64, 80)), flow[:, :, 0, 0][:, None].expand(-1, 2, -1), atol=1e-5)


def test_resize_flow_scales_values():
    flow = torch.full((1, 2, 64, 80), 4.0)
    out = resize_flow(flow, (32, 40))
    assert torch.allclose(out, torch.full_like(out, 2.0))


def test_bias_zero_when_gate_closed_and_peaked_at_target():
    pts_a = torch.tensor([[[10.3, 10.7], [5.2, 6.1]]])
    pts_b = grid_points(20, 20, 1)[None]                       # 0.5, 1.5, ... 19.5
    target = pts_a + torch.tensor([[[1.2, -1.4], [-2.1, 2.3]]])
    sigma = torch.tensor([[2.0, 4.0]])
    bias = kernel_bias(pts_a, target, pts_b, sigma, gate=torch.tensor([1.0]))
    assert bias.shape == (1, 2, 400) and (bias <= 0).all() and (bias >= -16).all()
    for n in range(2):
        best = pts_b[0][bias[0, n].argmax()]
        assert (best - target[0, n]).norm() < 1.0, (best, target[0, n])
    assert torch.allclose(kernel_bias(pts_a, target, pts_b, sigma, gate=torch.tensor([0.0])), torch.zeros(1, 2, 400))


def test_wider_sigma_and_farther_candidates():
    pts_a = torch.tensor([[[10.0, 10.0]]])
    pts_b = torch.tensor([[[10.0, 10.0], [16.0, 10.0], [30.0, 10.0]]])
    target = pts_a.clone()
    sharp = kernel_bias(pts_a, target, pts_b, torch.tensor([[2.0]]))
    wide = kernel_bias(pts_a, target, pts_b, torch.tensor([[6.0]]))
    assert sharp[0, 0].tolist() == [0.0, -4.5, -16.0]         # the last one is clipped at max_bias
    assert abs(wide[0, 0, 1].item() + 0.5) < 1e-6 and abs(wide[0, 0, 2].item() + 400.0 / 72.0) < 1e-6


def test_prior_end_to_end():
    H, W = 64, 80
    flow = torch.zeros(1, 2, H, W)
    flow[:, 0] = 5.0
    prior = EgoPrior(flow, torch.full((1, 1, H, W), -5.0), torch.tensor([1.0]), (H, W), min_sigma=1.0).resized((32, 40))
    pts_a = torch.tensor([[[4.0, 4.0]]])
    target, sigma = prior.target_and_sigma(pts_a)
    assert torch.allclose(target, torch.tensor([[[6.5, 4.0]]]), atol=1e-4)
    assert abs(sigma.item() - 1.0) < 0.01
    w = prior.consistency(pts_a, torch.tensor([[[6.5, 4.0]]]))
    assert w.item() > 0.99
    assert prior.consistency(pts_a, torch.tensor([[[30.0, 4.0]]])).item() < 1e-3


def test_epipolar_parallax_bias_is_sharp_across_and_free_along_the_ray():
    """Pure horizontal translation: epipolar lines are horizontal. Candidates on the query's row must barely be
    penalized when the along-ray tolerance is wide, candidates one row up/down strongly; gate 0 disables all."""
    from egomatch.conditioning import epipolar_parallax_bias, sampson_rigidity_weight
    from egomatch import geometry as G
    K = torch.tensor([[[500.0, 0, 320.0], [0, 500.0, 256.0], [0, 0, 1.0]]])
    u = torch.tensor([[1.0, 0.0, 0.0]])
    Fm = G.fundamental_from_E(G.essential_from_Ru(torch.eye(3)[None], u), K, K)
    pts_a = torch.tensor([[[100.0, 200.0]]])
    target = pts_a + torch.tensor([[[20.0, 0.0]]])
    pts_b = torch.tensor([[[120.0, 200.0], [160.0, 200.0], [120.0, 206.0], [120.0, 240.0]]])   # on ray: near, far; off ray
    sigma_perp, sigma_para = torch.tensor([[3.0]]), torch.tensor([[60.0]])
    bias = epipolar_parallax_bias(pts_a, target, pts_b, Fm, sigma_perp, sigma_para)
    assert bias.shape == (1, 1, 4) and (bias <= 0).all() and (bias >= -16).all()
    assert bias[0, 0, 0] > -0.01 and bias[0, 0, 1] > -0.3            # along the epipolar line: 40 px cost < 0.25
    assert bias[0, 0, 2] < -1.0 and bias[0, 0, 3] < -16.0 + 1e-3     # across the line: penalized
    assert torch.allclose(epipolar_parallax_bias(pts_a, target, pts_b, Fm, sigma_perp, sigma_para, gate=torch.tensor([0.0])),
                          torch.zeros(1, 1, 4))
    # A tight along-ray tolerance turns the band into a sharp anisotropic kernel around the target.
    sharp = epipolar_parallax_bias(pts_a, target, pts_b, Fm, sigma_perp, torch.tensor([[4.0]]))
    assert sharp[0, 0, 1] < -2.0
    # Rigidity: on-ray matches are static-consistent, off-ray matches are not.
    w = sampson_rigidity_weight(pts_a, pts_b, Fm, sigma_perp)
    assert w[0, 0] > 0.99 and w[0, 1] > 0.99 and w[0, 2] < 0.15 and w[0, 3] < 1e-10


def test_prior_uses_epipolar_bias_when_available():
    from egomatch.conditioning import rescale_fundamental
    from egomatch import geometry as G
    H, W = 64, 80
    K = torch.tensor([[[64.0, 0, 40.0], [0, 64.0, 32.0], [0, 0, 1.0]]])
    Fm = G.fundamental_from_E(G.essential_from_Ru(torch.eye(3)[None], torch.tensor([[1.0, 0.0, 0.0]])), K, K)
    flow = torch.zeros(1, 2, H, W)
    flow[:, 0] = 5.0
    prior = EgoPrior(flow, None, torch.tensor([1.0]), (H, W), min_sigma=2.0, Fmat=Fm)
    pts_a = torch.tensor([[[10.0, 20.0]]])
    pts_b = torch.tensor([[[15.0, 20.0], [15.0, 26.0]]])
    bias = prior.bias(pts_a, pts_b)
    assert bias[0, 0, 0] > bias[0, 0, 1]                 # the candidate off the epipolar line loses
    smaller = prior.resized((32, 40))
    assert torch.allclose(smaller.Fmat, rescale_fundamental(Fm, (H, W), (32, 40)))


def test_known_map_gates_the_bias_per_point():
    """``known`` (B, 1, H, W) says where the prior asserts a target: the bias of a query point over an unknown pixel
    is exactly zero, over a known one it is the bias gated by the per-pair gate; both kernels and ``resized`` keep it."""
    from egomatch.conditioning import epipolar_parallax_bias, grid_points
    from egomatch import geometry as G
    H, W = 64, 80
    flow = torch.zeros(1, 2, H, W)
    flow[:, 0] = 5.0
    known = torch.zeros(1, 1, H, W)
    known[..., :40] = 1.0                                           # the left half is known, the right half is not
    pts_a = torch.tensor([[[10.0, 10.0], [60.0, 10.0]]])
    pts_b = grid_points(20, 20, 1)[None]
    full = EgoPrior(flow, None, torch.tensor([1.0]), (H, W), min_sigma=2.0)
    prior = EgoPrior(flow, None, torch.tensor([1.0]), (H, W), min_sigma=2.0, known=known)
    bias = prior.bias(pts_a, pts_b)
    assert bias.shape == (1, 2, 400)
    assert torch.equal(bias[0, 1], torch.zeros(400))                # unknown: nothing is asserted
    assert torch.allclose(bias[0, 0], full.bias(pts_a, pts_b)[0, 0], atol=1e-6)
    assert torch.equal(prior.bias(pts_a, pts_b)[0, 1], torch.zeros(400))
    # the per-point map multiplies the per-pair gate
    gated = EgoPrior(flow, None, torch.tensor([0.5]), (H, W), min_sigma=2.0, known=known)
    assert torch.allclose(gated.bias(pts_a, pts_b)[0, 0], 0.5 * full.bias(pts_a, pts_b)[0, 0], atol=1e-6)
    assert (gated.bias(pts_a, pts_b)[0, 1] == 0).all()
    # the map follows a resize
    small = prior.resized((32, 40))
    assert small.known is not None and small.known.shape == (1, 1, 32, 40)
    assert torch.equal(small.bias(pts_a / 2, pts_b / 2)[0, 1], torch.zeros(400))
    # the anisotropic kernel gates per point as well
    K = torch.tensor([[[64.0, 0, 40.0], [0, 64.0, 32.0], [0, 0, 1.0]]])
    Fm = G.fundamental_from_E(G.essential_from_Ru(torch.eye(3)[None], torch.tensor([[1.0, 0.0, 0.0]])), K, K)
    aniso = EgoPrior(flow, None, torch.tensor([1.0]), (H, W), min_sigma=2.0, Fmat=Fm, known=known)
    aniso_full = EgoPrior(flow, None, torch.tensor([1.0]), (H, W), min_sigma=2.0, Fmat=Fm)
    b = aniso.bias(pts_a, pts_b)
    assert torch.equal(b[0, 1], torch.zeros(400)) and torch.allclose(b[0, 0], aniso_full.bias(pts_a, pts_b)[0, 0], atol=1e-6)
    # a per-point gate reaches both kernels directly
    one = torch.tensor([[[10.0, 10.0], [10.0, 10.0]]])
    other = torch.tensor([[[15.0, 10.0], [15.0, 16.0]]])
    assert torch.equal(kernel_bias(one, one, other, torch.tensor([[2.0, 2.0]]), gate=torch.tensor([[1.0, 0.0]]))[0, 1],
                       torch.zeros(2))
    assert torch.equal(epipolar_parallax_bias(one, one, other, Fm, torch.tensor([[2.0, 2.0]]), torch.tensor([[4.0, 4.0]]),
                                              gate=torch.tensor([[1.0, 0.0]]))[0, 1], torch.zeros(2))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
