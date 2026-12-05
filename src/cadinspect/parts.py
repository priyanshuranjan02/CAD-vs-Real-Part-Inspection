"""Part regions extracted from the CAD stencil mask."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class PartRegion:
    """One json part as seen in the CAD view.

    ``mask`` is stored *cropped to ``bbox``* (a 32-part assembly at 12 MP would
    otherwise keep ~12 MB per part). Use ``full_mask`` / ``resized`` / ``window``
    to get frame-aligned views; they reproduce exactly what the former
    full-resolution mask gave.
    """
    name: str
    value: int
    raw_pixels: int            # pixels with this stencil value before cleaning
    mask: np.ndarray           # cleaned binary mask (uint8) cropped to bbox; shape (0, 0) if not visible
    area: int                  # pixels after cleaning
    bbox: tuple                # x0, y0, x1, y1 (exclusive) of cleaned mask in the full frame, or None
    shape: Tuple[int, int]     # (H, W) of the full CAD frame

    @property
    def visible(self) -> bool:
        return self.area > 0

    @property
    def full_size(self) -> int:
        """Number of pixels in the full CAD frame (H * W)."""
        return int(self.shape[0] * self.shape[1])

    def full_mask(self, value: int = 1) -> np.ndarray:
        """Transient full-frame uint8 mask (0 / ``value``)."""
        out = np.zeros(self.shape, np.uint8)
        if self.bbox is not None:
            x0, y0, x1, y1 = self.bbox
            out[y0:y1, x0:x1] = self.mask * value
        return out

    def resized(self, size: Tuple[int, int], interpolation: int = cv2.INTER_NEAREST,
                value: int = 1) -> np.ndarray:
        """``cv2.resize`` of the full-frame mask to ``size`` = (width, height)."""
        return cv2.resize(self.full_mask(value), size, interpolation=interpolation)

    def window(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Equivalent of ``full_mask[y0:y1, x0:x1]`` (coordinates clamped like numpy slicing)."""
        H, W = self.shape
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        out = np.zeros((max(0, y1 - y0), max(0, x1 - x0)), np.uint8)
        if self.bbox is None or out.size == 0:
            return out
        bx0, by0, bx1, by1 = self.bbox
        ix0, iy0, ix1, iy1 = max(x0, bx0), max(y0, by0), min(x1, bx1), min(y1, by1)
        if ix0 < ix1 and iy0 < iy1:
            out[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = self.mask[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
        return out

    @property
    def type_key(self) -> str:
        return part_type_key(self.name)


def part_type_key(name: str) -> str:
    """Strip instance numbering so that 'large_washer_3' and 'Large_washer-1'
    both map to 'large_washer', 'Bolts_M8_2' -> 'bolts_m8' (the size code is kept
    because only numbers after a separator are treated as instance indices)."""
    key = name.strip().lower()
    prev = None
    while prev != key:
        prev = key
        key = re.sub(r"[\s_\-\.]+\d+$", "", key)
    return key or name.lower()


def extract_regions(labels: np.ndarray, part_map: List[Dict], min_area_frac: float = 2e-5,
                    open_kernel: int = 3) -> List[PartRegion]:
    """Build a cleaned binary mask for every part listed in the json.

    Rendered stencil masks contain thin 1-2 px seams of unrelated ids along
    the borders between parts (resampling / anti-aliasing). A small
    morphological opening followed by a connected-component area filter
    removes those seams so that only genuinely visible parts remain.
    """
    h, w = labels.shape
    min_area = max(20, int(min_area_frac * h * w))
    kernel = np.ones((open_kernel, open_kernel), np.uint8)
    regions = []
    for p in part_map:
        raw = (labels == p["value"]).astype(np.uint8)
        raw_px = int(raw.sum())
        clean = np.zeros_like(raw)
        if raw_px:
            opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    clean[lab == i] = 1
        area = int(clean.sum())
        bbox = None
        stored = np.zeros((0, 0), np.uint8)
        if area:
            ys, xs = np.nonzero(clean)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            stored = clean[bbox[1]:bbox[3], bbox[0]:bbox[2]].copy()   # copy: do not pin the full-frame array
        regions.append(PartRegion(p["name"], p["value"], raw_px, stored, area, bbox, (h, w)))
    return regions
