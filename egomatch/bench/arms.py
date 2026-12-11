"""Experimental arms.  Every arm returns matches in the pixels of the pair it is given, so one evaluation applies
to all of them.

  raw                 match the two images as they are
  deroll_sift         classical bootstrap: de-roll with the rotation a SIFT match + RANSAC similarity reads off
  warp_sift           classical bootstrap: SIFT -> RANSAC homography -> warp image 1, matches mapped back
  deroll_oracle       undo the camera roll exactly: upper bound of roll decoupling (it pays the resampling)
  deroll_n<sigma>     undo the roll with a Gaussian error of <sigma> degrees: what an imperfect roll estimate buys
  deroll_model        undo the roll a trained EpiHDec reports (est["roll"]);  warp_model / bias_model use its
                      predicted ego flow the same two ways as the oracle priors
  warp_<prior>        image 1 resampled into the frame of image 0 by an ego-flow prior, matched against image 0,
                      matches mapped back into image 1.  Prior: gt | n<sigma> = gt + smooth noise of <sigma> px | rot
  bias_<prior>        no resampling: the prior becomes an attention bias of the matcher (EfficientLoFTR, zero retraining)
  deroll_alt          de-roll with the estimate of a second runner (run_bench.py --prior2), e.g. the training-free anchor

run_bench.py adds selection arms on top of these (deroll_sel_sift, deroll_sel_alt): two de-rolls of the same matcher,
the pose with more RANSAC inliers is kept -- see SELECT_ARMS there.

A roll is an in-plane rotation of image 1 about its principal point, in place: the intrinsics stay valid and the
camera frame of image 1 is rotated about its optical axis (X_1' = Rz X_1).
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .matchers import LIGHTGLUE_FEATURES
from .metrics import gt_correspondence, apply_homography
from .pairs import Pair

cv2.setNumThreads(1)


# ---------------------------------------------------------------------------
# camera roll
# ---------------------------------------------------------------------------

def centre_intrinsics(h, w):
    return np.array([[1000.0, 0.0, (w - 1) / 2], [0.0, 1000.0, (h - 1) / 2], [0.0, 0.0, 1.0]])


def roll_matrix(K, theta_deg):
    """(M, A): A = K Rz K^-1 maps homogeneous pixels of image 1 to the rolled image (a rotation about the
    principal point, so the rolled image keeps the intrinsics K), M = A[:2, :] is its 2x3 affine form."""
    c, s = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    K = np.asarray(K, np.float64)
    A = K @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.linalg.inv(K)
    return A[:2, :], A


def _apply(M, pts):
    pts = np.asarray(pts, np.float64)
    return (M[:, :2] @ pts.T).T + M[:, 2]


def _rotate(array, M, interp, border_value=0.0):
    h, w = array.shape[:2]
    return cv2.warpAffine(np.ascontiguousarray(array), np.asarray(M, np.float64), (w, h), flags=interp,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


def roll_pair(pair: Pair, theta_deg) -> Pair:
    """Pair whose image 1 is rolled by ``theta_deg`` (ground truth updated: X_1' = Rz X_1, H' = M H)."""
    if theta_deg % 360 == 0:
        return pair
    h, w = pair.image1.shape[:2]
    K = pair.K1 if pair.K1 is not None else centre_intrinsics(h, w)
    M, A = roll_matrix(K, theta_deg)
    image1 = _rotate(pair.image1, M, cv2.INTER_LINEAR)
    depth1 = None if pair.depth1 is None else _rotate(pair.depth1, M, cv2.INTER_NEAREST)
    Rz = np.eye(4)
    Rz[:3, :3] = np.linalg.inv(K) @ A @ K                       # camera frame of image 1 about its optical axis
    T = None if pair.T_0to1 is None else Rz @ pair.T_0to1
    H = None if pair.H_0to1 is None else A @ pair.H_0to1
    flow, valid = pair.flow_0to1, pair.valid                          # stored GT flow: the target moved with image 1
    if flow is not None:
        gy, gx = _grid(*flow.shape[:2])
        uv1 = np.stack([gx, gy], -1) + flow
        uv1 = uv1 @ A[:2, :2].T + A[:2, 2]
        flow = (uv1 - np.stack([gx, gy], -1)).astype(np.float32)
        valid = valid & (uv1[..., 0] >= 1) & (uv1[..., 0] < flow.shape[1] - 2) & (uv1[..., 1] >= 1) & (uv1[..., 1] < flow.shape[0] - 2)
    return Pair(pair.image0, image1, pair.K0, pair.K1, T, pair.depth0, depth1, H, pair.name, {**pair.tag, "roll": theta_deg}, flow, valid)


def deroll_pair(pair: Pair, theta_hat):
    """Undo a roll of ``theta_hat`` degrees.  Returns the un-rolled pair and the affine map M with
    p_rolled = M @ p_unrolled, which carries matches of the un-rolled image 1 back to the given image."""
    h, w = pair.image1.shape[:2]
    K = pair.K1 if pair.K1 is not None else centre_intrinsics(h, w)
    M, A_minus = roll_matrix(K, -theta_hat)
    image1 = _rotate(pair.image1, M, cv2.INTER_LINEAR)
    depth1 = None if pair.depth1 is None else _rotate(pair.depth1, M, cv2.INTER_NEAREST)
    valid = cv2.warpAffine(np.ones((h, w), np.float32), M, (w, h), flags=cv2.INTER_NEAREST) > 0.99
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    back, A_plus = roll_matrix(K, theta_hat)
    Rz = np.eye(4)
    Rz[:3, :3] = np.linalg.inv(K) @ A_minus @ K                # the un-rolled camera frame: X'' = Rz(-theta) X'
    T = None if pair.T_0to1 is None else Rz @ pair.T_0to1
    H = None if pair.H_0to1 is None else A_minus @ pair.H_0to1
    unrolled = Pair(pair.image0, image1, pair.K0, pair.K1, T, pair.depth0, depth1, H, pair.name, pair.tag)
    return unrolled, back, valid


def valid_at(valid, pts):
    h, w = valid.shape
    pts = np.asarray(pts)
    if len(pts) == 0:
        return np.zeros(0, bool)
    x = np.rint(pts[:, 0]).astype(int)
    y = np.rint(pts[:, 1]).astype(int)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    keep = np.zeros(len(pts), bool)
    keep[inside] = valid[y[inside], x[inside]]
    return keep


# ---------------------------------------------------------------------------
# ego-flow priors
# ---------------------------------------------------------------------------

def _grid(h, w):
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    return gy, gx


def ego_flow(pair: Pair, fill=True):
    """(flow, valid): ground-truth flow of image 0 into image 1, (H, W, 2) float32, with p_1 = p_0 + flow(p_0).
    ``valid`` marks the pixels whose flow comes from a trustworthy depth correspondence; when ``fill`` is set the
    holes get the flow of their neighbourhood so that a warp has no gaps there (they stay invalid)."""
    uv1, reliable = gt_correspondence(pair.depth0, pair.K0, pair.K1, pair.T_0to1, pair.depth1)
    gy, gx = _grid(*reliable.shape)
    flow = (uv1 - np.stack([gx, gy], -1)).astype(np.float32)
    valid = reliable.copy()
    if fill and not valid.all():
        unknown = ~valid
        flow = np.where(valid[..., None], flow, 0.0)
        weight = valid.astype(np.float32)
        for _ in range(40):                                   # grow the known flow into the holes (box mean of neighbours)
            if not unknown.any():
                break
            num = cv2.blur(flow, (3, 3))
            den = cv2.blur(weight, (3, 3))
            grow = unknown & (den > 1e-6)
            flow[grow] = num[grow] / den[grow][:, None]
            weight[grow] = 1.0
            unknown &= ~grow
    flow[~np.isfinite(flow)] = 0.0
    return flow, valid


def homography_flow(pair: Pair, k0, k1, thresh_px=3.0):
    """Flow (image 0 -> image 1) of the homography that MAGSAC fits to a SIFT match of the pair; the identity when the
    fit has fewer than 20 inliers (the classical bootstrap "SIFT -> RANSAC homography -> warp")."""
    h, w = pair.image0.shape[:2]
    gy, gx = _grid(h, w)
    grid = np.stack([gx.ravel(), gy.ravel()], -1)
    H = None
    if len(k0) >= 12:
        H, inl = cv2.findHomography(np.asarray(k0, np.float64), np.asarray(k1, np.float64), cv2.USAC_MAGSAC, thresh_px,
                                    maxIters=10000, confidence=0.9999)
        if H is None or int(np.sum(inl)) < 20:
            H = None
    uv1 = apply_homography(H, grid) if H is not None else grid
    return (uv1 - grid).reshape(h, w, 2).astype(np.float32), np.ones((h, w), bool)


def rotation_flow(pair: Pair):
    """Flow of the rotation-only prior: K1 R K0^-1 for pose pairs (translation ignored: parallax is left to the
    matcher); for planar pairs the similarity transform (rotation + scale + shift) of the homography around the
    image centre, i.e. what a camera knows without the plane orientation."""
    h, w = pair.image0.shape[:2]
    gy, gx = _grid(h, w)
    if pair.T_0to1 is not None and pair.K0 is not None:
        K1 = pair.K1 if pair.K1 is not None else centre_intrinsics(h, w)
        H = K1 @ pair.T_0to1[:3, :3] @ np.linalg.inv(pair.K0)
    else:
        cx, cy = (w - 1) / 2, (h - 1) / 2
        probes = np.array([[cx, cy], [cx + w * 0.25, cy], [cx - w * 0.25, cy], [cx, cy + h * 0.25], [cx, cy - h * 0.25]])
        target = apply_homography(pair.H_0to1, probes)
        M, _ = cv2.estimateAffinePartial2D(probes.astype(np.float32), target.astype(np.float32))
        H = np.eye(3) if M is None else np.vstack([M, [0.0, 0.0, 1.0]])
    uv1 = apply_homography(H, np.stack([gx.ravel(), gy.ravel()], -1)).reshape(h, w, 2)
    return (uv1 - np.stack([gx, gy], -1)).astype(np.float32), np.ones((h, w), bool)


def smooth_noise(shape, sigma_px, rng):
    """Smooth Gaussian error field (correlation length 12 px) with the given standard deviation."""
    noise = rng.normal(size=shape).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 12.0)
    return noise * (sigma_px / (noise.std() + 1e-6))


def warp_image(image1, flow):
    """Image 1 resampled into the frame of image 0: warped(p) = image1(p + flow(p)).  Returns (warped, valid)."""
    h, w = flow.shape[:2]
    gy, gx = _grid(h, w)
    map_x, map_y = (gx + flow[..., 0]).astype(np.float32), (gy + flow[..., 1]).astype(np.float32)
    warped = cv2.remap(image1, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    valid = np.isfinite(map_x) & np.isfinite(map_y) & (map_x >= 1.0) & (map_x <= w - 2.0) & (map_y >= 1.0) & (map_y <= h - 2.0)
    return warped, cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def sample_flow(flow, pts):
    """Bilinear samples of a (H, W, 2) flow at points given in pixels (pixel centres)."""
    pts = np.asarray(pts, np.float64)
    if len(pts) == 0:
        return np.zeros((0, flow.shape[-1]), np.float32)
    x = np.clip(pts[:, 0], 0, flow.shape[1] - 1).astype(np.float32).reshape(-1, 1)
    y = np.clip(pts[:, 1], 0, flow.shape[0] - 1).astype(np.float32).reshape(-1, 1)
    return np.stack([cv2.remap(flow[..., c].astype(np.float32), x, y, interpolation=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE).reshape(-1) for c in range(flow.shape[-1])], 1)


# ---------------------------------------------------------------------------
# the arms
# ---------------------------------------------------------------------------

DEROLL_SIGMA = {"deroll_oracle": 0.0, "deroll_n5": 5.0, "deroll_n10": 10.0, "deroll_n15": 15.0}
# Tolerances (px) of the isotropic oracle biases.  "exact" uses 2 px on purpose: a 0.5 px peak starves the
# attention when the true target falls between keypoints (measured: worse than a 3 px tolerance).
BIAS_SIGMA = {"bias_gt": 2.0, "bias_n3": 3.0, "bias_n8": 8.0, "bias_rot": 16.0}


class Priors:
    """Ego-flow priors of the current pair, built on demand (they are shared by all methods and arms)."""

    def __init__(self, pair: Pair, rng):
        self.pair, self.rng, self.cache = pair, rng, {}
        self.suite = None                                                # set by run_arm, for the SIFT bootstrap
        self.raw = {}                                                    # matches of the raw arm, by method (see _deroll)
        self.has_prior = ((pair.depth0 is not None and pair.T_0to1 is not None and pair.K0 is not None)
                          or (pair.H_0to1 is not None and pair.depth0 is None))

    def has_depth(self):
        return self.pair.depth0 is not None and self.pair.T_0to1 is not None and self.pair.K0 is not None

    def flow(self, name):
        """(flow, valid) of prior ``name``: from depth + pose, or from the homography of a planar pair."""
        if name in self.cache:
            return self.cache[name]
        if self.pair.depth0 is None and self.pair.H_0to1 is not None:      # planar pair: the homography is the prior
            h, w = self.pair.image0.shape[:2]
            gy, gx = _grid(h, w)
            uv1 = apply_homography(self.pair.H_0to1, np.stack([gx.ravel(), gy.ravel()], -1)).reshape(h, w, 2)
            flow = (uv1 - np.stack([gx, gy], -1)).astype(np.float32)
            if name.startswith("n"):
                flow = flow + smooth_noise(flow.shape, float(name[1:]), self.rng)
            self.cache[name] = (flow, np.ones((h, w), bool))
            return self.cache[name]
        if name.startswith("n"):
            flow, valid = self.flow("gt")
            sigma = float(name[1:])
            flow = flow + smooth_noise(flow.shape, sigma, self.rng)
        elif name == "rot":
            flow, valid = rotation_flow(self.pair)
        elif name == "sift":
            flow, valid = homography_flow(self.pair, *self.sift())
        elif name == "gt":
            flow, valid = ego_flow(self.pair)
        else:
            raise ValueError(f"unknown prior {name}")
        self.cache[name] = (flow, valid)
        return flow, valid

    def sift(self):
        """(kpts0, kpts1) of the SIFT ratio-test match of the pair (the classical bootstrap)."""
        if "sift_matches" not in self.cache:                               # (not "sift": that key is the prior flow)
            self.cache["sift_matches"] = self.suite._match("sift", self.pair.image0, self.pair.image1, None)
        return self.cache["sift_matches"]

    def roll_sift(self):
        """Camera roll (degrees) that a SIFT match and a RANSAC similarity read off the pair: minus the in-plane
        rotation from image 1 to image 0 about the principal point, with the sign ``deroll_pair`` undoes.  None when
        fewer than 8 matches support it."""
        k0, k1 = self.sift()
        if len(k0) < 8:
            return None
        h, w = self.pair.image0.shape[:2]
        c = self.pair.K1[:2, 2] if self.pair.K1 is not None else np.array([(w - 1) / 2, (h - 1) / 2])
        M, inl = cv2.estimateAffinePartial2D((k1 - c).astype(np.float32), (k0 - c).astype(np.float32), method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0, maxIters=5000, confidence=0.999)
        if M is None or int(np.sum(inl)) < 8:
            return None
        return -float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))

    def bias(self, name, device):
        """EgoPrior for the attention-bias arms (isotropic tolerance, as in the pilot study).  The prior asserts a
        target only where the flow is valid: in the holes of a ground-truth flow (sky, occlusion, no depth) the flow
        is a fill from the neighbourhood, and asserting it at the oracle's tolerance turned a strong matcher's output
        into 2.5 times as many matches of which many were wrong (EfficientLoFTR on MegaDepth-1500, 2026-12-05)."""
        from ..conditioning import EgoPrior
        sigma = BIAS_SIGMA.get(name, 16.0)
        flow_name = {"bias_gt": "gt", "bias_n3": "n3", "bias_n8": "n8"}.get(name, "rot")
        flow, valid = self.flow(flow_name)
        h, w = flow.shape[:2]
        import torch
        return EgoPrior(torch.from_numpy(flow).permute(2, 0, 1)[None].to(device),
                        torch.full((1, 1, h, w), 2.0 * np.log(sigma), device=device), None, (h, w), min_sigma=0.5,
                        known=torch.from_numpy(valid.astype(np.float32))[None, None].to(device))


def _deroll(suite, method, pair: Pair, theta_hat, raw=None):
    """Undo a roll of ``theta_hat`` degrees, match, and carry the matches of image 1 back to the given pair.
    ``raw``, the matches of the given pair, spares the matching when there is nothing to undo (an exact de-roll of an
    un-rolled pair): the same border rule is applied to them, so the result is the one the matching would give."""
    unrolled, back, valid = deroll_pair(pair, theta_hat)
    if theta_hat == 0.0 and raw is not None:
        keep = valid_at(valid, raw[1])
        return raw[0][keep].astype(np.float32), _apply(back, raw[1][keep]).astype(np.float32)
    k0, k1d = suite.match(method, unrolled.image0, unrolled.image1)
    keep = valid_at(valid, k1d)
    return k0[keep].astype(np.float32), _apply(back, k1d[keep]).astype(np.float32)


def _warp(suite, method, pair: Pair, flow, valid):
    """Image 1 into the frame of image 0 by ``flow``, match, matches mapped back into image 1."""
    warped, wvalid = warp_image(pair.image1, flow)
    k0, k1w = suite.match(method, pair.image0, warped)
    keep = valid_at(wvalid & valid, k1w)
    return k0[keep].astype(np.float32), (k1w[keep] + sample_flow(flow, k1w[keep])).astype(np.float32)


def _bias(suite, method, pair: Pair, prior):
    """The prior as additive attention bias, through the zero-retraining adapter of the matcher."""
    import time
    import torch
    from ..conditioning import eloftr as C_eloftr
    from ..conditioning import lightglue as C_lightglue
    suite._sync()
    start = time.perf_counter()
    if method in LIGHTGLUE_FEATURES:
        f0, f1 = suite.feats(method, pair.image0), suite.feats(method, pair.image1)
        if f0["keypoints"].shape[1] == 0 or f1["keypoints"].shape[1] == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        out = C_lightglue.run(suite.lightglue_conditioned(method), f0, f1, prior)
        m0 = out["matches0"][0]
        keep = m0 > -1
        k0, k1 = f0["keypoints"][0][keep], f1["keypoints"][0][m0[keep]]
    elif method == "eloftr":
        from .matchers import _pad32
        gray = lambda im: torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))[None, None].float().to(suite.device) / 255.0  # noqa: E731
        t0, t1 = gray(pair.image0), gray(pair.image1)
        hw = (t0.shape[2:], t1.shape[2:])
        out = C_eloftr.run(suite.eloftr_conditioned(), _pad32(t0), _pad32(t1), prior)
        k0, k1 = out["mkpts0_f"], out["mkpts1_f"]
        inside = lambda k, h_w: (k[:, 0] >= 0) & (k[:, 0] < h_w[1]) & (k[:, 1] >= 0) & (k[:, 1] < h_w[0])  # noqa: E731
        keep = inside(k0, hw[0]) & inside(k1, hw[1])
        k0, k1 = k0[keep], k1[keep]
    else:
        raise ValueError(f"there is no attention-bias adapter for {method}")
    suite._sync()
    suite.last_ms = 1000.0 * (time.perf_counter() - start)
    return k0.float().cpu().numpy().astype(np.float32), k1.float().cpu().numpy().astype(np.float32)


MODEL_ARMS = ("deroll_model", "warp_model", "bias_model", "bias_model_iso", "bias_model_nogate")


def needs_model(arm) -> bool:
    """Whether the arm needs the output of a trained EpiHDec."""
    return arm in MODEL_ARMS


def model_prior(est, arm):
    """The EpiHDec's prior as the ``bias_model*`` arms use it: ``_iso`` drops the epipolar anisotropy (isotropic
    kernel on the same flow and tolerance), ``_nogate`` applies the full-strength bias whatever the predicted
    reliability is (the default scales the bias by the gate)."""
    from ..conditioning import EgoPrior
    prior = est["prior"]
    if arm == "bias_model":
        return prior
    if arm == "bias_model_iso":
        return EgoPrior(prior.flow, prior.log_variance, prior.gate, prior.image_hw, min_sigma=prior.min_sigma)
    if arm == "bias_model_nogate":
        return EgoPrior(prior.flow, prior.log_variance, None, prior.image_hw, min_sigma=prior.min_sigma, Fmat=prior.Fmat,
                        log_var_perp=prior.log_var_perp, log_var_para=prior.log_var_para, static_prob=prior.static_prob)
    raise ValueError(f"{arm} is not a bias arm")



def run_arm(suite, method, arm, pair: Pair, roll, priors: Priors, est=None, est_alt=None):
    """Matches of ``arm`` for (method, pair).  ``roll`` is the camera roll that was applied to the pair, ``est``
    the output of a trained EpiHDec for the pair (needed by the ``*_model`` arms) and ``est_alt`` the output of a
    second runner (``deroll_alt``)."""
    if arm == "raw":
        priors.raw[method] = match = suite.match(method, pair.image0, pair.image1)
        return match
    priors.suite = suite
    if arm == "deroll_sift":                                            # classical bootstrap: the roll a SIFT match reads off
        theta_hat = priors.roll_sift()
        return suite.match(method, pair.image0, pair.image1) if theta_hat is None else _deroll(suite, method, pair, theta_hat)
    if arm in DEROLL_SIGMA:
        sigma = DEROLL_SIGMA[arm]
        theta_hat = roll + (float(priors.rng.normal(0.0, sigma)) if sigma > 0 else 0.0)
        return _deroll(suite, method, pair, theta_hat, priors.raw.get(method))
    if arm == "deroll_model":
        return _deroll(suite, method, pair, float(est["roll"]))
    if arm == "deroll_alt":
        return _deroll(suite, method, pair, float(est_alt["roll"]))
    if arm.startswith("warp_"):
        if arm == "warp_model":
            flow, valid = est["flow"], est.get("valid", np.ones(est["flow"].shape[:2], bool))    # a decoupler may mark pixels it cannot warp
        elif arm == "warp_sift":                                        # classical bootstrap: SIFT -> RANSAC homography -> warp
            flow, valid = priors.flow("sift")
        elif priors.has_prior:
            flow, valid = priors.flow(arm[len("warp_"):])
        else:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        return _warp(suite, method, pair, flow, valid)
    if arm.startswith("bias_model"):
        return _bias(suite, method, pair, model_prior(est, arm))
    if arm.startswith("bias_"):
        return _bias(suite, method, pair, priors.bias(arm, suite.device))
    raise ValueError(f"unknown arm {arm}")
