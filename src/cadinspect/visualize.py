"""Rendering of inspection results.

Produces, for every real photo:
  1_present.jpg   CAD render | real photo, parts found PRESENT highlighted in green
  2_absent.jpg    CAD render | real photo, parts found ABSENT highlighted in red
                  (on the photo: where the part should be, hatched)
  3_overview.jpg  both colours + a table of every part in the json
  crops/          per-part CAD / photo close-ups for the HTML report
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detector import ABSENT, NOT_VISIBLE, PRESENT, InspectionResult
from .edges import pose_matrix

GREEN = (46, 204, 64)     # BGR
RED = (40, 40, 230)
GREY = (150, 150, 150)
WHITE = (255, 255, 255)
DARK = (35, 35, 35)
STATUS_COLOR = {PRESENT: GREEN, ABSENT: RED, NOT_VISIBLE: GREY}
STATUS_LABEL = {PRESENT: "PRESENT", ABSENT: "ABSENT", NOT_VISIBLE: "NOT VISIBLE"}

_ASSETS = Path(__file__).parent / "assets"


def _font(size: int, bold: bool = False):
    names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for n in names:
        p = _ASSETS / n
        try:
            return ImageFont.truetype(str(p), size)
        except OSError:
            pass
    for n in (["arialbd.ttf"] if bold else ["arial.ttf"]):
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _rgb(c):
    return (c[2], c[1], c[0])


# --------------------------------------------------------------------------- masks
def _display_mask(region, pose, scale: float, size: Tuple[int, int]) -> np.ndarray:
    """Part mask at display resolution, optionally moved to its fitted pose."""
    m = cv2.resize(region.mask * 255, size, interpolation=cv2.INTER_AREA)
    m = (m > 127).astype(np.uint8)
    if pose is not None:
        cx, cy, dx, dy, rot = pose
        A = pose_matrix(cx * scale, cy * scale, dx * scale, dy * scale, rot)
        m = cv2.warpAffine(m, A, size, flags=cv2.INTER_NEAREST)
    return m


def _hatch(shape, spacing=9, thickness=2) -> np.ndarray:
    h, w = shape
    canvas = np.zeros((h, w), np.uint8)
    for k in range(-h, w, spacing):
        cv2.line(canvas, (k, 0), (k + h, h), 1, thickness)
    return canvas


def _paint(img: np.ndarray, m: np.ndarray, color, fill_alpha: float, outline: int,
           hatch: bool = False, external_only: bool = False):
    if not m.any():
        return
    if fill_alpha > 0:
        sel = m > 0
        img[sel] = (img[sel] * (1 - fill_alpha) + np.array(color) * fill_alpha).astype(np.uint8)
    if hatch:
        hm = (_hatch(m.shape) > 0) & (m > 0)
        img[hm] = color
    mode = cv2.RETR_EXTERNAL if external_only else cv2.RETR_LIST
    cnts, _ = cv2.findContours(m, mode, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, WHITE, outline + 2, cv2.LINE_AA)
    cv2.drawContours(img, cnts, -1, color, outline, cv2.LINE_AA)


# --------------------------------------------------------------------------- badges
class _BadgePlacer:
    def __init__(self, w, h):
        self.w, self.h, self.taken = w, h, []

    def place(self, m: np.ndarray, r: int) -> Tuple[int, int]:
        ys, xs = np.nonzero(m)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        cx, cy = int(xs.mean()), int(ys.mean())
        cands = [(x1 + r, y0 - r), (x0 - r, y0 - r), (x1 + r, y1 + r), (x0 - r, y1 + r),
                 (x1 + r, cy), (x0 - r, cy), (cx, y0 - r), (cx, y1 + r), (cx, cy)]
        if (x1 - x0) * (y1 - y0) > 0.2 * self.w * self.h:     # big structural part
            cands = [(x0 + 2 * r, y0 + 2 * r), (x1 - 2 * r, y0 + 2 * r)] + cands
        for (x, y) in cands:
            x = int(np.clip(x, r + 2, self.w - r - 2)); y = int(np.clip(y, r + 2, self.h - r - 2))
            if all((x - a) ** 2 + (y - b) ** 2 > (2.2 * r) ** 2 for a, b in self.taken):
                self.taken.append((x, y))
                return x, y
        x, y = int(np.clip(cands[0][0], r, self.w - r)), int(np.clip(cands[0][1], r, self.h - r))
        self.taken.append((x, y))
        return x, y


def _draw_badges(img: np.ndarray, badges: List[Tuple[int, int, str, tuple]], r: int) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = _font(int(r * 1.05), bold=True)
    for x, y, txt, col in badges:
        d.ellipse([x - r, y - r, x + r, y + r], fill=_rgb(col), outline=(255, 255, 255), width=2)
        d.text((x, y), txt, fill=(255, 255, 255), font=f, anchor="mm")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------- panels
def _panel(base: np.ndarray, res: InspectionResult, statuses, use_pose: bool, scale: float,
           large_frac: float = 0.05, hatch_absent: bool = False) -> np.ndarray:
    h, w = base.shape[:2]
    img = base.copy()
    placer = _BadgePlacer(w, h)
    r = max(11, int(w / 95))
    badges = []
    order = sorted(range(len(res.parts)), key=lambda i: -res.parts[i].cad_visible_pixels)
    for i in order:
        p, reg = res.parts[i], res.regions[i]
        if p.status not in statuses or not reg.visible:
            continue
        pose = p._pose if (use_pose and p.status == PRESENT) else None
        m = _display_mask(reg, pose, scale, (w, h))
        if not m.any():
            continue
        large = p.cad_visible_pixels > large_frac * reg.mask.size
        col = STATUS_COLOR[p.status]
        if large:
            # structural part: outer outline only (its holes are where other
            # parts sit and would otherwise look like extra outlines)
            _paint(img, m, col, 0.0, max(2, w // 500), external_only=True)
        else:
            _paint(img, m, col, 0.33 if p.status == PRESENT else 0.25, max(2, w // 450),
                   hatch=hatch_absent and p.status == ABSENT)
        badges.append((m, str(p.stencil_value), col))
    out = []
    for m, txt, col in badges:
        x, y = placer.place(m, r)
        out.append((x, y, txt, col))
    return _draw_badges(img, out, r)


def _header(width: int, title: str, subtitle: str, height: int = 64) -> np.ndarray:
    pil = Image.new("RGB", (width, height), (30, 34, 40))
    d = ImageDraw.Draw(pil)
    d.text((16, 8), title, fill=(255, 255, 255), font=_font(24, True))
    d.text((16, 38), subtitle, fill=(200, 205, 210), font=_font(17))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = _font(20, True)
    bb = d.textbbox((0, 0), text, font=f)
    d.rectangle([0, 0, bb[2] + 20, bb[3] + 14], fill=(0, 0, 0))
    d.text((10, 6), text, fill=(255, 255, 255), font=f)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _table(res: InspectionResult, height: int, width: int = 640) -> np.ndarray:
    pil = Image.new("RGB", (width, height), (250, 250, 250))
    d = ImageDraw.Draw(pil)
    parts = sorted(res.parts, key=lambda p: ({ABSENT: 0, PRESENT: 1, NOT_VISIBLE: 2}[p.status], p.stencil_value))
    n = len(parts)
    top = 50
    row = max(14, min(34, (height - top - 10) // max(n, 1)))
    fs = max(10, int(row * 0.55))
    d.text((14, 12), "Part list (from json)", fill=(20, 20, 20), font=_font(20, True))
    f, fb = _font(fs), _font(fs, True)
    for k, p in enumerate(parts):
        y = top + k * row
        if k % 2 == 0:
            d.rectangle([0, y, width, y + row], fill=(238, 240, 243))
        col = _rgb(STATUS_COLOR[p.status])
        cy = y + row // 2
        rr = max(5, row // 2 - 3)
        d.ellipse([12, cy - rr, 12 + 2 * rr, cy + rr], fill=col)
        d.text((12 + rr, cy), str(p.stencil_value), fill=(255, 255, 255), font=_font(max(8, int(rr * 1.1)), True), anchor="mm")
        name = p.name if len(p.name) <= 40 else p.name[:18] + "..." + p.name[-19:]
        d.text((20 + 2 * rr, cy), name, fill=(25, 25, 25), font=f, anchor="lm")
        stat = STATUS_LABEL[p.status]
        if p.presence_score is not None:
            stat += f"  {p.presence_score:.2f}"
        d.text((width - 14, cy), stat, fill=col, font=fb, anchor="rm")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def render_all(res: InspectionResult, cad: np.ndarray, out_dir: Path, real_name: str,
               panel_width: int = 1400, large_frac: float = 0.05) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    H, W = cad.shape[:2]
    s = panel_width / W
    size = (panel_width, int(round(H * s)))
    cad_d = cv2.resize(cad, size, interpolation=cv2.INTER_AREA)
    real_d = cv2.resize(res.real_aligned, size, interpolation=cv2.INTER_AREA)
    c = res.counts()
    sub = (f"Present: {c[PRESENT]}   Absent: {c[ABSENT]}   "
           f"Not visible in this CAD view (cannot be verified): {c[NOT_VISIBLE]}")
    files = {}

    def save(name, img):
        p = out_dir / name
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        files[name.split(".")[0]] = p.name

    # 1. present parts in CAD and real
    a = _caption(_panel(cad_d, res, {PRESENT}, False, s, large_frac), "CAD render")
    b = _caption(_panel(real_d, res, {PRESENT}, True, s, large_frac), "Real photo")
    body = np.hstack([a, np.full((size[1], 8, 3), 255, np.uint8), b])
    save("1_present.jpg", np.vstack([_header(body.shape[1], f"PARTS PRESENT  -  {real_name}", sub), body]))

    # 2. absent parts
    a = _caption(_panel(cad_d, res, {ABSENT}, False, s, large_frac), "CAD render (where the part should be)")
    b = _caption(_panel(real_d, res, {ABSENT}, False, s, large_frac, hatch_absent=True), "Real photo (missing)")
    body = np.hstack([a, np.full((size[1], 8, 3), 255, np.uint8), b])
    title = f"PARTS ABSENT IN REAL IMAGE  -  {real_name}"
    if c[ABSENT] == 0:
        title += "   (none - all visible parts found)"
    save("2_absent.jpg", np.vstack([_header(body.shape[1], title, sub), body]))

    # 3. overview with table
    a = _caption(_panel(cad_d, res, {PRESENT, ABSENT}, False, s, large_frac), "CAD render")
    b = _caption(_panel(real_d, res, {PRESENT, ABSENT}, True, s, large_frac, hatch_absent=True), "Real photo")
    t = _table(res, size[1])
    body = np.hstack([a, np.full((size[1], 8, 3), 255, np.uint8), b, np.full((size[1], 8, 3), 255, np.uint8), t])
    save("3_overview.jpg", np.vstack([_header(body.shape[1], f"INSPECTION OVERVIEW  -  {real_name}",
                                               sub + "     (green = present, red = absent)"), body]))

    # crops for html report
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(exist_ok=True)
    for p, reg in zip(res.parts, res.regions):
        if p.status == NOT_VISIBLE or p.cad_visible_pixels > large_frac * reg.mask.size:
            continue
        x0, y0, x1, y1 = reg.bbox
        pad = int(0.6 * max(x1 - x0, y1 - y0)) + 10
        X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
        cad_c = cad[Y0:Y1, X0:X1].copy()
        real_c = res.real_aligned[Y0:Y1, X0:X1].copy()
        col = STATUS_COLOR[p.status]
        m = reg.mask[Y0:Y1, X0:X1]
        cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(cad_c, cnts, -1, col, 3, cv2.LINE_AA)
        if p.status == PRESENT and p._pose is not None:
            cx, cy, dx, dy, rot = p._pose
            A = pose_matrix(cx - X0, cy - Y0, dx, dy, rot)
            mm = cv2.warpAffine(m, A, (X1 - X0, Y1 - Y0), flags=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(mm, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(real_c, cnts, -1, col, 3, cv2.LINE_AA)
        k = 220 / max(cad_c.shape[:2])
        pair = np.hstack([cv2.resize(cad_c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA),
                          np.full((int(round(cad_c.shape[0] * k)), 4, 3), 255, np.uint8),
                          cv2.resize(real_c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)])
        cv2.imwrite(str(crops_dir / f"part_{p.stencil_value:03d}.jpg"), pair, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return files
