"""RIFT2 in vectorised PyTorch: the steps of the authors' MATLAB code (github LJY-RS/RIFT2-multimodal-matching-rotation:
FeatureDetection.m, kptsOrientation.m, orientation.m, calculate_oritation_hist.m, FeatureDescribe.m,
extract_patches.m; the demo's parameters), with the phase congruency of the Python port that tools/external_match.py
uses (github canyagmur/RIFT2-multimodal-matching-rotation-python).  The Python port follows the MATLAB code step by
step but loops over the keypoints in Python -- about 20 s per 840 x 840 image on this host, against 2 s for the phase
congruency itself -- so the main orientations and the descriptors are computed for all keypoints at once here (on the
GPU when there is one).  Where the port and MATLAB differ in a detail, MATLAB is followed:

* the circular window of the orientation histogram is the exact disc of ``strel('disk', 48, 0)``, not an ellipse;
* ``hist`` with centres 1 .. 6 puts a value into the nearest centre (MATLAB), not the one below (numpy's histogram);
* the cells of the descriptor start at MATLAB's ``round((j - 1) * size / no + 1)`` (half rounds away from zero).

Run:  python tools/rift_fast.py  (a check against the port on an exported MegaDepth image).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch


def phase_congruency(gray, nscale=4, norient=6):
    """The corner-strength map ``m`` normalised to [0, 1] and the even responses ``eo`` as MATLAB's ``eo{s, o}``
    (scale, orientation, H, W), from the Python port (its directory on PYTHONPATH: it imports ``src.phase_congruency``)."""
    from src.phase_congruency.phasecong import phasecong
    m, _, _, _, _, eo, _ = phasecong(gray, nscale=nscale, norient=norient, minWaveLength=3, mult=1.6, sigmaOnf=0.75, g=3, k=1)
    return ((m - m.min()) / (m.max() - m.min())).astype(np.float32), np.transpose(eo, (1, 0, 2, 3))


class RIFT2:
    """Detection, main orientations and descriptors of RIFT2, vectorised.  ``device``: ``cpu`` or ``cuda``."""

    def __init__(self, device="cpu", npt=5000, patch=96, no=6):
        self.device, self.npt, self.no = torch.device(device), int(npt), int(no)
        self.half = int(patch) // 2
        side = 2 * self.half + 1
        sigma = self.half / 3.0                                                     # calculate_oritation_hist.m: sigma = radius / 3
        y, x = np.mgrid[-self.half:self.half + 1, -self.half:self.half + 1].astype(np.float32)
        disc = (x * x + y * y <= self.half * self.half).astype(np.float32)         # strel('disk', radius, 0)
        self.window = torch.from_numpy(np.exp(-(x * x + y * y) / (2 * sigma * sigma)) * disc).to(self.device)
        self.xg, self.yg = (torch.from_numpy(g.reshape(-1)).to(self.device) for g in (x, y))
        self.edges = [int(np.floor(j * side / self.no + 0.5)) for j in range(self.no + 1)]       # MATLAB's round(j * size / no)

    @staticmethod
    def detect(m, npt):
        """FAST on the normalised corner-strength map, the ``npt`` strongest (FeatureDetection.m): (N, 2) integer (x, y)."""
        fast = cv2.FastFeatureDetector_create(threshold=1, nonmaxSuppression=True)
        kps = sorted(fast.detect((m * 255).astype(np.uint8), None), key=lambda k: k.response, reverse=True)[:npt]
        return np.round(np.array([k.pt for k in kps], np.float32).reshape(-1, 2)).astype(np.int64)

    def _labels(self, values):
        """MATLAB's ``hist(x, 1:no)``: the nearest centre, values outside going to the first and the last bin (0-based here)."""
        return torch.floor(values + 0.5).long().clamp(1, self.no) - 1

    def orient(self, m, pts):
        """The main orientations of the integer keypoints ``pts`` (N, 2): (N', 2) keypoints and (N',) angles in degrees --
        a keypoint with several peaks of the orientation histogram appears several times (kptsOrientation.m)."""
        n, r = len(pts), self.half
        if n == 0:
            return np.zeros((0, 2), np.int64), np.zeros((0,), np.float32)
        sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
        gx = cv2.filter2D(m, cv2.CV_32F, sobel, borderType=cv2.BORDER_REPLICATE)
        gy = cv2.filter2D(m, cv2.CV_32F, sobel.T, borderType=cv2.BORDER_REPLICATE)
        mag = torch.from_numpy(np.sqrt(gx * gx + gy * gy)).to(self.device)
        ang = torch.from_numpy(np.degrees(np.arctan2(gy, gx)) % 360.0).to(self.device)
        height, width = mag.shape
        x, y = (torch.from_numpy(pts[:, i]).to(self.device) for i in (0, 1))
        keep = (x >= r) & (x <= width - 1 - r) & (y >= r) & (y <= height - 1 - r)          # a full window, or the keypoint is dropped
        x, y = x[keep], y[keep]
        if len(x) == 0:
            return np.zeros((0, 2), np.int64), np.zeros((0,), np.float32)
        span = torch.arange(-r, r + 1, device=self.device)
        rows, cols = (y[:, None] + span[None])[:, :, None], (x[:, None] + span[None])[:, None, :]
        w = mag[rows, cols] * self.window                                                # (N, S, S): gradient * Gaussian * disc
        bins = torch.floor(ang[rows, cols] * (24.0 / 360.0) + 0.5).long() % 24            # round(angle * n / 360)
        t = torch.zeros(len(x), 24, device=self.device).scatter_add_(1, bins.reshape(len(x), -1), w.reshape(len(x), -1))
        roll = lambda k: torch.roll(t, k, 1)  # noqa: E731
        hist = (roll(2) + roll(-2)) / 16.0 + 4.0 * (roll(1) + roll(-1)) / 16.0 + 6.0 * t / 16.0
        prev, nxt = roll(1), roll(-1)
        peak = (hist > prev) & (hist > nxt) & (hist > hist.max(1, keepdim=True).values * 0.8)      # ORI_PEAK_RATIO = 0.8
        k = torch.arange(24, device=self.device)[None]
        par = (k.float() + 0.5 * (prev - nxt) / (prev + nxt - 2.0 * hist)) * peak.float()
        par = torch.where(par < 0, par + 24.0, par)
        par = torch.where(par >= 24.0, par - 24.0, par)
        where = torch.nonzero(peak)                                                     # keypoints first: MATLAB's loop over the peaks
        out_pts = torch.stack((x[where[:, 0]], y[where[:, 0]]), 1)
        return out_pts.cpu().numpy(), (15.0 * par[peak]).cpu().numpy().astype(np.float32)

    def describe(self, eo, pts, angles):
        """The descriptors (N', no * no * no), unit norm, of the oriented keypoints: the maximum-index map of the first
        four scales (FeatureDescribe.m), sampled on the patch rotated by the main orientation (extract_patches.m), shifted
        so that the dominant index is 1, and histograms of ``no`` cells by ``no`` cells (MATLAB's order: cell, index)."""
        n, half = len(pts), self.half
        if n == 0:
            return np.zeros((0, self.no ** 3), np.float32)
        mim = torch.from_numpy(np.abs(eo[:4]).sum(0).argmax(0).astype(np.float32) + 1.0).to(self.device)  # index 1..no
        height, width = mim.shape
        x = torch.from_numpy(np.clip(np.round(pts[:, 0]), 0, width - 1).astype(np.float32)).to(self.device)
        y = torch.from_numpy(np.clip(np.round(pts[:, 1]), 0, height - 1).astype(np.float32)).to(self.device)
        t = torch.from_numpy(np.deg2rad(angles).astype(np.float32)).to(self.device)
        c, s = torch.cos(t)[:, None], torch.sin(t)[:, None]
        xr = (c * self.xg[None] - s * self.yg[None] + x[:, None]).reshape(-1)               # R = [[cos, -sin], [sin, cos]]
        yr = (s * self.xg[None] + c * self.yg[None] + y[:, None]).reshape(-1)
        xf, yf = torch.floor(xr).long(), torch.floor(yr).long()
        xp, yp = xr - xf, yr - yf
        valid = ((xf >= 0) & (xf <= width - 2) & (yf >= 0) & (yf <= height - 2)).float()   # outside: 0
        i1 = yf.clamp(0, height - 2) * width + xf.clamp(0, width - 2)
        flat = mim.reshape(-1)
        value = (1 - yp) * (xp * flat[i1 + 1] + (1 - xp) * flat[i1]) \
            + yp * (xp * flat[i1 + width + 1] + (1 - xp) * flat[i1 + width])
        patch = (value * valid).reshape(n, -1)                                            # (N, S * S)
        ones = torch.ones_like(patch)
        idx = torch.zeros(n, self.no, device=self.device).scatter_add_(1, self._labels(patch), ones).argmax(1).float()
        rot = patch - idx[:, None] + 1.0                                                  # the dominant index becomes 1
        rot = torch.where(rot < 0, rot + self.no, rot).reshape(n, 2 * half + 1, 2 * half + 1)
        cells = []
        for j in range(self.no):
            for i in range(self.no):
                clip = rot[:, self.edges[j]:self.edges[j + 1], self.edges[i]:self.edges[i + 1]].reshape(n, -1)
                cells.append(torch.zeros(n, self.no, device=self.device).scatter_add_(1, self._labels(clip), torch.ones_like(clip)))
        des = torch.stack(cells, 1).reshape(n, self.no, self.no, self.no).permute(0, 3, 2, 1).reshape(n, -1)  # (index, column, row)
        des = des / des.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return des.cpu().numpy().astype(np.float32)

    def run(self, gray):
        """ keypoints (N', 2) float32 and descriptors (N', no^3) of one grayscale image."""
        m, eo = phase_congruency(gray)
        pts = self.detect(m, self.npt)
        pts, angles = self.orient(m, pts)
        return pts.astype(np.float32), self.describe(eo, pts, angles)


if __name__ == "__main__":
    import json
    import sys
    import time

    sys.path.insert(0, "/data/egomatch_work/repos/rift2")          # the port, for the comparison
    from src.RIFT2 import RIFT2 as Port

    rec = json.loads(open("/data/egomatch_work/results/export/roll_md1500/pairs.jsonl").readline())
    img = cv2.imread(rec["image0"], cv2.IMREAD_GRAYSCALE)
    fast = RIFT2("cuda" if torch.cuda.is_available() else "cpu")
    port = Port()
    t0 = time.perf_counter()
    m, eo = phase_congruency(img)
    t1 = time.perf_counter()
    pts = fast.detect(m, fast.npt)
    t2 = time.perf_counter()
    kpts, angles = fast.orient(m, pts)
    t3 = time.perf_counter()
    des = fast.describe(eo, kpts, angles)
    t4 = time.perf_counter()
    print(f"phase congruency {t1 - t0:.2f} s | detection {t2 - t1:.2f} s | orientation {t3 - t2:.2f} s | description {t4 - t3:.2f} s | {len(kpts)} oriented keypoints")
    # rotation invariance: the descriptors at corresponding points of an image and its copy rotated by 60 degrees
    # (reflected border), for this port and for the Python port it replaces
    height, width = img.shape
    phi = 60.0
    rot_mat = cv2.getRotationMatrix2D((width / 2, height / 2), phi, 1.0)
    rotated = cv2.warpAffine(img, rot_mat, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rng = np.random.default_rng(0)
    pts = np.stack([rng.integers(150, width - 150, 600), rng.integers(150, height - 150, 600)], 1).astype(np.int64)
    moved = np.round((rot_mat[:, :2] @ pts.T).T + rot_mat[:, 2]).astype(np.int64)
    mA, eoA = phase_congruency(img)
    mB, eoB = phase_congruency(rotated)
    port = Port()

    def port_orient(m, p):
        k = port.compute_orientation(p.T.astype(np.float64), m.astype(np.float64))
        return np.round(k[:2].T).astype(np.int64), k[2]

    def port_describe(eo, k, a):
        return port.feature_description((height, width), eo, np.vstack([k.T.astype(np.float64), a])).T

    for name, orient, describe in (("this port     ", fast.orient, fast.describe), ("the Python port", port_orient, port_describe)):
        kA, aA = orient(mA, pts)
        kB, aB = orient(mB, moved)
        where = [{}, {}]
        for i, (x, y) in enumerate(kA):
            where[0].setdefault((int(x), int(y)), []).append(i)
        for i, (x, y) in enumerate(kB):
            where[1].setdefault((int(x), int(y)), []).append(i)
        pairs = [(p, q) for p, q in zip(map(tuple, pts), map(tuple, moved)) if len(where[0].get(p, [])) == 1 and len(where[1].get(q, [])) == 1]
        dA, dB = describe(eoA, kA, aA), describe(eoB, kB, aB)
        cos, residual = [], []
        for p, q in pairs:
            i, j = where[0][p][0], where[1][q][0]
            cos.append(float(dA[i] @ dB[j]))
            residual.append(((float(np.atleast_1d(aB[j])[0]) - float(np.atleast_1d(aA[i])[0]) - phi + 180.0) % 360.0) - 180.0)
        ii, jj = rng.integers(0, len(dA), 4000), rng.integers(0, len(dB), 4000)
        cos, residual = np.array(cos), np.array(residual)
        print(f"{name}: {len(pairs)} keypoints with one main orientation in both images | descriptor cosine at corresponding points: "
              f"median {np.median(cos):.3f}, share above 0.9 {np.mean(cos > 0.9):.3f} | at random pairs: median {np.median(np.einsum('ij,ij->i', dA[ii], dB[jj])):.3f} | "
              f"main orientation minus the image rotation: median {np.median(residual):.2f} deg, within 1 deg for {np.mean(np.abs(residual) < 1):.2f}")

