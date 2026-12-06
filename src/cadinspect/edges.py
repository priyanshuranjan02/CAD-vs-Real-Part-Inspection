"""Orientation-aware edge matching (LINE-MOD style).

The CAD render and the photo look very different (materials, colours,
lighting, background), so pixel or texture comparison does not transfer.
What *does* transfer is geometry: if a part is physically there, the
photo shows intensity/colour edges along the part's silhouette, with the
same orientation as the silhouette in the CAD mask.

For each part we therefore:
  1. take the outline of its CAD mask as a template of oriented points,
  2. build orientation-specific edge-response maps of the photo,
  3. search a small window of translations / in-plane rotations for the
     pose with the highest mean response ("contour support").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class GradientField:
    strength: np.ndarray   # normalised edge strength in [0, 1]
    theta: np.ndarray      # gradient direction (radians)


@dataclass
class ContourTemplate:
    xs: np.ndarray
    ys: np.ndarray
    theta: np.ndarray      # outward normal direction of the silhouette
    cx: float
    cy: float


@dataclass
class PoseMatch:
    score: float           # mean oriented-edge response along the contour (0..1)
    dx: float              # translation (working-scale pixels)
    dy: float
    rot: float             # in-plane rotation about the part centroid (radians)
    coverage: float = 1.0  # fraction of the outline samples that fall inside the photo at this pose
    # oriented-edge response of every outline sample at this pose (0 for samples outside the photo),
    # in template order; lets callers see *where* along the outline the support is
    sample_resp: Optional[np.ndarray] = field(default=None, repr=False, compare=False)


def gradient_field(bgr: np.ndarray, region_mask: np.ndarray, norm_percentile: float = 97.0,
                   blur_sigma: float = 1.0) -> GradientField:
    """Colour gradient: per pixel, the Lab channel with the strongest gradient."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), blur_sigma)
    gx = np.stack([cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3) for c in range(3)], -1)
    gy = np.stack([cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3) for c in range(3)], -1)
    mag = np.sqrt(gx * gx + gy * gy)
    idx = mag.argmax(-1)[..., None]
    gx = np.take_along_axis(gx, idx, -1)[..., 0]
    gy = np.take_along_axis(gy, idx, -1)[..., 0]
    m = np.take_along_axis(mag, idx, -1)[..., 0]
    sel = m[region_mask > 0] if region_mask is not None and region_mask.any() else m.ravel()
    tau = max(float(np.percentile(sel, norm_percentile)), 1e-3)
    return GradientField(np.clip(m / tau, 0, 1).astype(np.float32), np.arctan2(gy, gx).astype(np.float32))


def response_maps(field: GradientField, roi: Tuple[int, int, int, int], n_bins: int = 16,
                  selectivity: int = 8, spread: int = 3) -> np.ndarray:
    """Per orientation bin b: strength * |cos(theta - b)|^k, max-filtered by `spread`.

    |cos|^k with k=8 accepts edges within roughly +-25 deg of the expected
    direction; polarity is ignored (a part may be lighter or darker than
    what is behind it). Returns array (n_bins, h, w) for the roi.
    """
    x0, y0, x1, y1 = roi
    e = field.strength[y0:y1, x0:x1]
    th = field.theta[y0:y1, x0:x1]
    k = np.ones((spread, spread), np.uint8)
    out = np.empty((n_bins, y1 - y0, x1 - x0), np.float32)
    for b in range(n_bins):
        out[b] = cv2.dilate(e * np.abs(np.cos(th - b * np.pi / n_bins)) ** selectivity, k)
    return out


def contour_template(mask: np.ndarray, max_points: int = 3000) -> ContourTemplate:
    """Oriented boundary points of a binary mask."""
    m = (mask > 0).astype(np.uint8)
    f = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1)
    boundary = (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)
    ys, xs = np.nonzero(boundary)
    if len(xs) > max_points:
        sel = np.linspace(0, len(xs) - 1, max_points).astype(int)
        xs, ys = xs[sel], ys[sel]
    th = np.arctan2(gy[ys, xs], gx[ys, xs])
    cy, cx = np.argwhere(m > 0).mean(0) if m.any() else (0.0, 0.0)
    return ContourTemplate(xs.astype(np.float32), ys.astype(np.float32), th.astype(np.float32),
                           float(cx), float(cy))


def _eval(R: np.ndarray, tpl: ContourTemplate, ox: int, oy: int, offs_x: np.ndarray,
          offs_y: np.ndarray, rot: float, with_coverage: bool = False):
    """Contour support for every translation (offs_x[i], offs_y[i]) at one rotation.

    Score = (sum of the oriented responses at the outline samples) / (number of ALL samples).
    A sample that falls outside the image contributes zero and lowers ``coverage`` (the in-frame
    fraction). Earlier versions clipped such samples to the nearest border pixel, so many samples
    re-used the same border pixels and a pose pushed out of the frame could score artificially
    high; for outlines that are fully in frame the result is unchanged (bit-identical).
    """
    resp, valid = _gather(R, tpl, ox, oy, offs_x, offs_y, rot)
    score = resp.sum(1) / resp.shape[1]
    return (score, valid.mean(1)) if with_coverage else score


def _gather(R: np.ndarray, tpl: ContourTemplate, ox: int, oy: int, offs_x: np.ndarray,
            offs_y: np.ndarray, rot: float):
    """Per-sample oriented responses (n_shifts, n_samples) and the in-frame mask; out-of-frame -> 0."""
    n_bins, h, w = R.shape
    c, s = np.cos(rot), np.sin(rot)
    X0 = tpl.cx + c * (tpl.xs - tpl.cx) - s * (tpl.ys - tpl.cy) - ox
    Y0 = tpl.cy + s * (tpl.xs - tpl.cx) + c * (tpl.ys - tpl.cy) - oy
    b = np.round(np.mod(tpl.theta + rot, np.pi) / (np.pi / n_bins)).astype(np.int64) % n_bins
    Xi = np.round(X0[None, :] + offs_x[:, None]).astype(np.int64)
    Yi = np.round(Y0[None, :] + offs_y[:, None]).astype(np.int64)
    valid = (Xi >= 0) & (Xi < w) & (Yi >= 0) & (Yi < h)
    resp = R[b[None, :], np.clip(Yi, 0, h - 1), np.clip(Xi, 0, w - 1)]   # clip only keeps the gather in range
    resp[~valid] = 0.0
    return resp, valid


def pose_search(field: GradientField, tpl: ContourTemplate, radius: int,
                rotations_deg: Sequence[float], n_bins: int = 16, selectivity: int = 8,
                spread: int = 3, min_coverage: float = 0.6) -> PoseMatch:
    """Exhaustive search over translations in [-radius, radius]^2 and the given
    rotations, coarse (step 2) then refined (step 1) around the best pose.

    Poses that leave less than ``min_coverage`` of the outline inside the photo are rejected. If every
    pose is rejected the part gets score 0 and the coverage of the un-shifted outline.
    """
    if len(tpl.xs) == 0:
        return PoseMatch(0.0, 0.0, 0.0, 0.0)
    H, W = field.strength.shape
    max_r = int(np.ceil(np.hypot(tpl.xs - tpl.cx, tpl.ys - tpl.cy).max()))
    pad = radius + 4
    x0 = max(0, int(tpl.cx) - max_r - pad); y0 = max(0, int(tpl.cy) - max_r - pad)
    x1 = min(W, int(tpl.cx) + max_r + pad + 1); y1 = min(H, int(tpl.cy) + max_r + pad + 1)
    R = response_maps(field, (x0, y0, x1, y1), n_bins, selectivity, spread)

    step = 2 if radius > 6 else 1
    g = np.arange(-radius, radius + 1, step)
    GX, GY = np.meshgrid(g, g)
    GX, GY = GX.ravel(), GY.ravel()
    best = PoseMatch(-1.0, 0, 0, 0)
    for rd in rotations_deg:
        rot = np.deg2rad(rd)
        sc, cov = _eval(R, tpl, x0, y0, GX, GY, rot, with_coverage=True)
        sc = np.where(cov >= min_coverage, sc, -1.0)
        i = int(sc.argmax())
        if sc[i] > best.score:
            best = PoseMatch(float(sc[i]), float(GX[i]), float(GY[i]), float(rot), float(cov[i]))
    if best.score < 0:      # every candidate pose pushed too much of the outline out of the frame
        z = np.zeros(1)
        resp0, valid0 = _gather(R, tpl, x0, y0, z, z, 0.0)
        return PoseMatch(0.0, 0.0, 0.0, 0.0, float(valid0.mean()), resp0[0].copy())
    if step > 1:
        f = np.arange(-1, 2)
        FX, FY = np.meshgrid(f, f)
        FX = FX.ravel() + best.dx; FY = FY.ravel() + best.dy
        sc, cov = _eval(R, tpl, x0, y0, FX, FY, best.rot, with_coverage=True)
        sc = np.where(cov >= min_coverage, sc, -1.0)
        i = int(sc.argmax())
        if sc[i] > best.score:
            best = PoseMatch(float(sc[i]), float(FX[i]), float(FY[i]), best.rot, float(cov[i]))
    resp, _ = _gather(R, tpl, x0, y0, np.array([best.dx]), np.array([best.dy]), best.rot)
    best.sample_resp = resp[0].copy()
    return best


def pose_matrix(cx: float, cy: float, dx: float, dy: float, rot: float) -> np.ndarray:
    """2x3 affine: rotate about (cx, cy) by rot, then translate by (dx, dy)."""
    c, s = np.cos(rot), np.sin(rot)
    return np.array([[c, -s, cx - c * cx + s * cy + dx],
                     [s, c, cy - s * cx - c * cy + dy]], np.float32)
