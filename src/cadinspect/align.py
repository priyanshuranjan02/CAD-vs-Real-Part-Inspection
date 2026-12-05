"""Global CAD -> photo alignment refinement.

The sample photos were taken from (almost) the CAD camera viewpoint, so the
two images are already roughly registered. This step removes the residual
global shift / zoom by matching the outlines of *all* visible parts at once
against the photo's oriented edges. It is intentionally conservative: the
correction is only applied if it clearly improves the match.
"""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from .edges import ContourTemplate, _eval, contour_template, gradient_field, response_maps


def refine_global_alignment(real: np.ndarray, regions: List, fg_mask: np.ndarray,
                            work_size: int = 1000, max_shift_frac: float = 0.04,
                            scales=(0.97, 0.985, 1.0, 1.015, 1.03),
                            min_gain: float = 0.01) -> Tuple[np.ndarray, dict]:
    H, W = real.shape[:2]
    s = work_size / max(H, W)
    small = cv2.resize(real, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA)
    fg = cv2.resize(fg_mask.astype(np.uint8), small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    field = gradient_field(small, fg)
    h, w = small.shape[:2]
    R = response_maps(field, (0, 0, w, h))

    xs, ys, th = [], [], []
    for r in regions:
        if not r.visible:
            continue
        m = cv2.resize(r.mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if m.sum() < 10:
            continue
        t = contour_template(m, max_points=800)
        xs.append(t.xs); ys.append(t.ys); th.append(t.theta)
    if not xs:
        return real, {"applied": False, "reason": "no visible parts"}
    xs = np.concatenate(xs); ys = np.concatenate(ys); th = np.concatenate(th)
    ys_fg, xs_fg = np.nonzero(fg)
    cx, cy = (float(xs_fg.mean()), float(ys_fg.mean())) if len(xs_fg) else (w / 2, h / 2)

    rad = int(max_shift_frac * max(w, h))
    g = np.arange(-rad, rad + 1, 1)
    GX, GY = np.meshgrid(g, g)
    GX, GY = GX.ravel(), GY.ravel()
    base = float(_eval(R, ContourTemplate(xs, ys, th, cx, cy), 0, 0, np.array([0]), np.array([0]), 0.0)[0])
    best = (base, 1.0, 0, 0)
    for sc in scales:
        tpl = ContourTemplate(cx + sc * (xs - cx), cy + sc * (ys - cy), th, cx, cy)
        vals = _eval(R, tpl, 0, 0, GX, GY, 0.0)
        i = int(vals.argmax())
        if vals[i] > best[0]:
            best = (float(vals[i]), sc, int(GX[i]), int(GY[i]))
    score, sc, dx, dy = best
    info = {"score_before": round(base, 4), "score_after": round(score, 4),
            "scale": sc, "dx_px": round(dx / s, 1), "dy_px": round(dy / s, 1)}
    if score - base < min_gain or (sc == 1.0 and dx == 0 and dy == 0):
        info["applied"] = False
        return real, info
    # Map CAD coords -> photo coords, then resample photo into the CAD frame.
    CX, CY = cx / s, cy / s
    A = np.array([[sc, 0, CX * (1 - sc) + dx / s],
                  [0, sc, CY * (1 - sc) + dy / s]], np.float32)
    aligned = cv2.warpAffine(real, A, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT_101)
    info["applied"] = True
    return aligned, info
