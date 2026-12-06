"""Global CAD -> photo alignment refinement (translation, scale, bounded rotation).

The sample photos were taken from (almost) the CAD camera viewpoint, so the
two images are already roughly registered. This step removes the residual
*global* misregistration (one transform for the whole assembly, as opposed
to the per-part pose search in ``edges.pose_search``) by matching the
outlines of *all* visible parts at once against the photo's oriented edges.

Model
-----
A photo point is related to a CAD point by a similarity transform about the
centroid ``C`` of the CAD foreground::

    p_photo = C + scale * M(a) @ (p_cad - C) + t,      M(a) = [[cos a, sin a], [-sin a, cos a]]

``a`` is the in-plane rotation in degrees, positive = counter-clockwise on
screen (the ``cv2.getRotationMatrix2D`` convention). Rotating about the
object centroid keeps rotation and translation nearly decoupled.

Search strategy (coarse to fine)
--------------------------------
1. *Coarse* (``coarse_size`` px long side): joint grid over rotation, scale
   and translation. Cheap because the images are small.
2. *Fine* (``work_size`` px): a small local grid around the coarse optimum,
   using the full-detail contour templates. If the coarse stage finds no
   rotation worth applying, the fine stage reproduces the original
   translation/scale-only result exactly.

A rotation is accepted only if it beats the best zero-rotation fit by
``rotation_min_gain``; this stops noise from introducing spurious rotations.
The correction is applied (to the photo, once, through a single affine warp)
only if it improves the match by ``min_gain``.

Memory: candidate shifts are scored in chunks so the temporary index arrays
stay a few tens of MB regardless of image size (the previous implementation
built one (n_shifts x n_points) matrix: several GB-scale temporaries on
12 MP photos).

Out-of-frame contour samples count as zero response (see ``edges._eval``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .edges import contour_template, gradient_field, response_maps

# upper bound on the number of (shift, contour point) pairs scored per chunk
_CHUNK_ELEMENTS = 1_500_000


@dataclass
class _Level:
    """Response maps + oriented contour points of all visible parts at one resolution."""
    R: np.ndarray        # (n_bins, h, w) oriented edge responses of the photo
    xs: np.ndarray       # template points (float32)
    ys: np.ndarray
    theta: np.ndarray    # outward normal direction of each template point
    cx: float            # transform centre (foreground centroid)
    cy: float
    scale: float         # this level's pixels per full-resolution pixel
    n_bins: int

    @property
    def shape(self) -> Tuple[int, int]:
        return self.R.shape[1], self.R.shape[2]


def _build_level(real: np.ndarray, regions: List, fg_mask: np.ndarray, size: int,
                 max_points_per_part: int, max_total_points: Optional[int] = None) -> Optional[_Level]:
    H, W = real.shape[:2]
    s = size / max(H, W)
    small = cv2.resize(real, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA)
    fg = cv2.resize(fg_mask.astype(np.uint8), small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    gfield = gradient_field(small, fg)
    h, w = small.shape[:2]
    R = response_maps(gfield, (0, 0, w, h))
    del gfield

    xs, ys, th = [], [], []
    for r in regions:
        if not r.visible:
            continue
        m = r.resized((w, h))
        if m.sum() < 10:
            continue
        t = contour_template(m, max_points=max_points_per_part)
        xs.append(t.xs); ys.append(t.ys); th.append(t.theta)
    if not xs:
        return None
    xs, ys, th = np.concatenate(xs), np.concatenate(ys), np.concatenate(th)
    if max_total_points is not None and len(xs) > max_total_points:
        sel = np.linspace(0, len(xs) - 1, max_total_points).astype(int)
        xs, ys, th = xs[sel], ys[sel], th[sel]
    ys_fg, xs_fg = np.nonzero(fg)
    cx, cy = (float(xs_fg.mean()), float(ys_fg.mean())) if len(xs_fg) else (w / 2, h / 2)
    return _Level(R, xs, ys, th, cx, cy, s, R.shape[0])


def _transform_points(lv: _Level, scale: float, rot_deg: float):
    """Template points under (scale, rotation) about the level centre.

    The scaling arithmetic (float32) and the rotation expression deliberately
    mirror the original implementation so that, for rot_deg == 0, scores are
    bit-identical to the translation/scale-only search it replaced.
    """
    cx, cy = lv.cx, lv.cy
    xs = cx + scale * (lv.xs - cx)
    ys = cy + scale * (lv.ys - cy)
    a = np.deg2rad(rot_deg)
    c, s = np.cos(a), np.sin(a)
    X = cx + c * (xs - cx) + s * (ys - cy)
    Y = cy - s * (xs - cx) + c * (ys - cy)
    # screen-CCW rotation a turns an edge normal of direction phi into phi - a
    b = np.round(np.mod(lv.theta - a, np.pi) / (np.pi / lv.n_bins)).astype(np.int64) % lv.n_bins
    return X, Y, b


def _score_shifts(lv: _Level, X: np.ndarray, Y: np.ndarray, b: np.ndarray,
                  gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Mean oriented-edge response of the contour for every shift (gx[i], gy[i]).

    Processed in chunks of shifts so memory stays bounded (see _CHUNK_ELEMENTS).
    Samples that fall outside the image contribute zero (they are not clipped onto border pixels,
    which would inflate the score); fully in-frame outlines score exactly as before.
    """
    n_bins, h, w = lv.R.shape
    flat = lv.R.reshape(-1)
    n = len(X)
    base = (b * (h * w)).astype(np.int64)
    out = np.empty(len(gx), np.float64)
    step = max(1, _CHUNK_ELEMENTS // max(n, 1))
    for i in range(0, len(gx), step):
        sx = gx[i:i + step, None]
        sy = gy[i:i + step, None]
        Xi = np.round(X[None, :] + sx).astype(np.int64)
        Yi = np.round(Y[None, :] + sy).astype(np.int64)
        valid = (Xi >= 0) & (Xi < w) & (Yi >= 0) & (Yi < h)
        resp = flat[base[None, :] + np.clip(Yi, 0, h - 1) * w + np.clip(Xi, 0, w - 1)]
        resp[~valid] = 0.0
        out[i:i + step] = resp.mean(1)
    return out


def _grid(radius: int, cx: int = 0, cy: int = 0):
    g = np.arange(-radius, radius + 1, 1)
    GX, GY = np.meshgrid(g + cx, g + cy)
    return GX.ravel(), GY.ravel()


def _rotation_grid(max_deg: float, step_deg: float) -> np.ndarray:
    if max_deg <= 0 or step_deg <= 0:
        return np.array([0.0])
    k = int(np.floor(max_deg / step_deg + 1e-9))
    return np.arange(-k, k + 1) * step_deg


def refine_global_alignment(real: np.ndarray, regions: List, fg_mask: np.ndarray,
                            work_size: int = 1000, max_shift_frac: float = 0.04,
                            scales: Sequence[float] = (0.97, 0.985, 1.0, 1.015, 1.03),
                            min_gain: float = 0.01, max_rotation_deg: float = 5.0,
                            rotation_step_deg: float = 1.0, rotation_min_gain: float = 0.01,
                            coarse_size: int = 400) -> Tuple[np.ndarray, dict]:
    """Estimate and remove global translation / scale / in-plane rotation.

    Returns the photo resampled into the CAD frame (or the unchanged photo if
    no worthwhile correction was found) and an info dict with the estimate.
    """
    H, W = real.shape[:2]
    scales = tuple(scales)

    fine = _build_level(real, regions, fg_mask, work_size, max_points_per_part=800)
    if fine is None:
        return real, {"applied": False, "reason": "no visible parts"}
    s = fine.scale

    # ---- score of the un-corrected photo (identity) -------------------------
    X, Y, b = _transform_points(fine, 1.0, 0.0)
    z = np.array([0])
    base = float(_score_shifts(fine, X, Y, b, z, z)[0])

    # ---- stage 1: coarse joint search over rotation x scale x shift ---------
    coarse = _build_level(real, regions, fg_mask, coarse_size, max_points_per_part=150,
                          max_total_points=900)
    rotations = _rotation_grid(max_rotation_deg, rotation_step_deg)
    if coarse is None:
        coarse = fine
    ch, cw = coarse.shape
    c_rad = max(1, int(max_shift_frac * max(cw, ch)))
    GX, GY = _grid(c_rad)
    best_by_rot = {}            # rot -> (score, scale_idx, dx, dy)
    for rot in rotations:
        best = (-1.0, 0, 0, 0)
        for k, sc in enumerate(scales):
            X, Y, b = _transform_points(coarse, sc, float(rot))
            vals = _score_shifts(coarse, X, Y, b, GX, GY)
            i = int(vals.argmax())
            if vals[i] > best[0]:
                best = (float(vals[i]), k, int(GX[i]), int(GY[i]))
        best_by_rot[float(rot)] = best
    zero_key = min(best_by_rot, key=abs)
    zero_score = best_by_rot[zero_key][0]
    rot_star = max(best_by_rot, key=lambda r: best_by_rot[r][0])
    use_rot = rot_star != 0.0 and best_by_rot[rot_star][0] - zero_score >= rotation_min_gain
    chosen_rot = rot_star if use_rot else zero_key
    c_score, c_k, c_dx, c_dy = best_by_rot[chosen_rot]

    # ---- stage 2: fine local refinement around the coarse optimum -----------
    ratio = fine.scale / coarse.scale
    f_dx0, f_dy0 = int(round(c_dx * ratio)), int(round(c_dy * ratio))
    f_rad = int(np.ceil(2 * ratio)) + 3
    FX, FY = _grid(f_rad, f_dx0, f_dy0)
    fine_scales = [scales[j] for j in range(max(0, c_k - 1), min(len(scales), c_k + 2))]
    if use_rot:
        half = rotation_step_deg / 2.0
        fine_rots = [float(r) for r in (chosen_rot + np.array([-half, -half / 2, 0.0, half / 2, half]))
                     if abs(r) <= max_rotation_deg + 1e-9]
    else:
        fine_rots = [0.0]
    best = (base, 1.0, 0, 0, 0.0)
    for rot in fine_rots:
        for sc in fine_scales:
            X, Y, b = _transform_points(fine, sc, rot)
            vals = _score_shifts(fine, X, Y, b, FX, FY)
            i = int(vals.argmax())
            if vals[i] > best[0]:
                best = (float(vals[i]), sc, int(FX[i]), int(FY[i]), rot)
    score, sc, dx, dy, rot = best

    info = {"score_before": round(base, 4), "score_after": round(score, 4),
            "scale": sc, "rotation_deg": round(rot, 3), "dx_px": round(dx / s, 1), "dy_px": round(dy / s, 1),
            "rotation_search_deg": [float(rotations.min()), float(rotations.max())],
            "rotation_accepted": bool(use_rot),
            # True => the photo may be rotated more than the search allows; results are then unreliable
            "rotation_at_search_bound": bool(max_rotation_deg > 0 and abs(rot) >= max_rotation_deg - 1e-9)}
    identity = (sc == 1.0 and dx == 0 and dy == 0 and rot == 0.0)
    if score - base < min_gain or identity:
        info["applied"] = False
        return real, info

    # Map CAD coords -> photo coords, then resample the photo into the CAD frame.
    CX, CY = fine.cx / s, fine.cy / s
    a = np.deg2rad(rot)
    L = sc * np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    t = np.array([CX, CY]) - L @ np.array([CX, CY]) + np.array([dx / s, dy / s])
    A = np.hstack([L, t[:, None]]).astype(np.float32)
    aligned = cv2.warpAffine(real, A, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT_101)
    info["applied"] = True
    return aligned, info
