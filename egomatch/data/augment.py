"""Camera view augmentation with exact ground truth.

Changing what a camera sees of a static scene, without moving it, is a homography of the image: a roll about the optical
axis (``K R K^-1``), a scale about the principal point and a shift of the principal point (a change of the intrinsics,
``K' = T(d) S(s) K``).  Applying such a homography to image A with (roll ``R_a``, intrinsics ``K_a'``) and to image B
with (``R_b``, ``K_b'``) gives a new *valid* pair whose pose, intrinsics, depth and flow are known exactly:

    X_A' = R_a X_A,  X_B' = R_b X_B        T_0to1' = T_b @ T_0to1 @ T_a^-1        K_0' = K_a',  K_1' = K_b'   (T: the rolls)

Rolling both images independently yields relative in-plane rotations of any angle although every real video sequence
contains only small ones (``RollCamera(prob, max_angle)``).  Shrinking and shifting them independently (``min_scale < 1``)
yields pairs in which nothing stays where it was.  Without it a matcher learns that the target lies where the query is,
because that is the best answer on pairs that move little: the cells of the simulation pairs move 0.1 cells in median
and 7 % of the MegaDepth cells stay within two cells, and the coarse matcher of the first training run answered "same
cell" on 96-98 % of the cells while its accuracy fell from 0.19 to 0.01 (2026-12-05).  Corners that leave the frame become
invalid (``valid`` masks), which the ground-truth construction respects.

``flow_id0`` (2, H, W): where the SAME pixel of the original image lies in the new image B, p -> F_b F_a^-1 p.  A cell whose
true target lies close to it did not move between the two views; the coarse matching loss leaves such cells out
(``losses.make_targets``: ``identity_cells``), because "the target is where the query was before the shift" is otherwise
free to learn from the position the tokens carry (pilots p11-p15, 2026-12-05).
"""
from __future__ import annotations

import cv2
import numpy as np


def _rotation_z(deg: float) -> np.ndarray:
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _pose(R: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    return T


def _intrinsics(K: np.ndarray, scale: float, shift: np.ndarray) -> np.ndarray:
    """``K' = T(d) S(s) K``: the image scaled by ``s`` about the principal point, which is then moved by ``d`` pixels."""
    out = K.copy()
    out[0] *= scale
    out[1] *= scale
    out[:2, 2] += shift
    return out


def _warp(array, M, interpolation, border):
    h, w = array.shape[:2]
    return cv2.warpPerspective(array, M, (w, h), flags=interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


class RollCamera:
    """Dataset-side augmentation operating on the canvas item produced by ``data.build_item``.

    Per image: a roll (with probability ``prob`` uniform in +-``max_angle``, otherwise in +-``small_angle``) and, when
    ``min_scale < 1``, a scale uniform in log between ``min_scale`` and 1 about the principal point, the shrunk content
    then placed uniformly in the canvas.  ``min_scale = 1`` (default) is the roll alone: the behaviour before 2026-12-05."""

    def __init__(self, prob: float = 0.5, max_angle: float = 180.0, small_angle: float = 5.0, min_scale: float = 1.0):
        self.prob, self.max_angle, self.small_angle = prob, max_angle, small_angle
        self.min_scale = float(min_scale)
        if not 0.0 < self.min_scale <= 1.0:
            raise ValueError(f"min_scale must lie in (0, 1], not {min_scale}")

    def _angle(self):
        if np.random.random() < self.prob:
            return float(np.random.uniform(-self.max_angle, self.max_angle))
        return float(np.random.uniform(-self.small_angle, self.small_angle))

    def _view(self, item, side: str):
        """(scale, shift of the principal point) of one image: the content shrunk by ``s`` is placed at a random top-left
        corner of the canvas, so the relative shift of the two images covers the slack of the canvas."""
        if self.min_scale >= 1.0:
            return 1.0, np.zeros(2)
        s = float(np.exp(np.random.uniform(np.log(self.min_scale), 0.0)))
        content = (item["valid" + side] > 0.5).reshape(item["valid" + side].shape[0], -1)
        rows, cols = np.nonzero(content.any(axis=1))[0], np.nonzero(content.any(axis=0))[0]
        h1, w1 = (int(rows[-1]) + 1, int(cols[-1]) + 1) if len(rows) and len(cols) else content.shape
        H, W = item["image" + side].shape[:2]
        top = np.array([np.random.uniform(0.0, max(0.0, W - s * w1)), np.random.uniform(0.0, max(0.0, H - s * h1))])
        return s, top + (s - 1.0) * item["K" + side][:2, 2]            # c' = top + s c = c + d

    def __call__(self, item, angles=None, views=None):
        """``angles`` = (image A, image B) in degrees and ``views`` = ((scale, shift) of A, of B) override the random
        draws (tests, reproducibility)."""
        theta_a, theta_b = angles if angles is not None else (self._angle(), self._angle())
        (s_a, d_a), (s_b, d_b) = views if views is not None else (self._view(item, "0"), self._view(item, "1"))
        if abs(theta_a) < 1e-3 and abs(theta_b) < 1e-3 and s_a == 1.0 and s_b == 1.0 and not d_a.any() and not d_b.any():
            return item
        R_a, R_b = _rotation_z(theta_a), _rotation_z(theta_b)
        K0, K1 = item["K0"], item["K1"]
        K0n, K1n = _intrinsics(K0, s_a, d_a), _intrinsics(K1, s_b, d_b)
        # A 3D point at pixel p of the old image sits at pixel F p in the new camera, F = K' R K^-1.
        F_a = K0n @ R_a @ np.linalg.inv(K0)
        F_b = K1n @ R_b @ np.linalg.inv(K1)
        # cv2.warpPerspective takes the SOURCE -> DESTINATION matrix (it inverts it internally), so the new
        # image is warp(image, F): new(p') = image(F^-1 p').
        for key, F in (("image0", F_a), ("depth0", F_a), ("valid0", F_a), ("static0", F_a),
                       ("image1", F_b), ("depth1", F_b), ("valid1", F_b)):
            interpolation = cv2.INTER_LINEAR if key.startswith("image") else cv2.INTER_NEAREST
            border = 0 if key != "static0" else 1.0                      # unknown content is treated as static
            item[key] = _warp(item[key], F, interpolation, border)
        # A pixel p' of the new image shows the old pixel p = F_a^-1 p'; an old pixel q moves to q' = F_b q in image B.
        h, w = item["image0"].shape[:2]
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        inv_a = np.linalg.inv(F_a).astype(np.float32)
        src = np.stack([gx, gy, np.ones_like(gx)], -1).astype(np.float32) @ inv_a.T
        px, py = (src[..., 0] / src[..., 2]).astype(np.float32), (src[..., 1] / src[..., 2]).astype(np.float32)
        outside = (px < 0) | (px > w - 1) | (py < 0) | (py > h - 1)

        def in_b(x, y):
            dst = np.stack([x, y, np.ones_like(x)], -1).astype(np.float32) @ F_b.astype(np.float32).T
            return dst[..., 0] / dst[..., 2], dst[..., 1] / dst[..., 2]

        qx, qy = in_b(px, py)                                       # the same old pixel: no motion of the scene
        item["flow_id0"] = np.stack([qx - gx, qy - gy]).astype(np.float32)
        item["flow_id0"][:, outside] = 0.0
        if item["has_flow"]:
            # the old target q = p + flow(p) of the stored flow moves to q' = F_b q
            flow = item["flow_obs0"]
            qx = px + cv2.remap(flow[0], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            qy = py + cv2.remap(flow[1], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            qx, qy = in_b(qx, qy)
            item["flow_obs0"] = np.stack([qx - gx, qy - gy]).astype(np.float32)
            item["flow_obs0"][:, outside] = 0.0
            item["valid0"] = item["valid0"] * (~outside)
        item["K0"], item["K1"] = K0n, K1n
        item["T_0to1"] = _pose(R_b) @ item["T_0to1"] @ np.linalg.inv(_pose(R_a))
        return item
