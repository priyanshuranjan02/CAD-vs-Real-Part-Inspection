"""Part regions extracted from the CAD stencil mask."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np


@dataclass
class PartRegion:
    name: str
    value: int
    raw_pixels: int            # pixels with this stencil value before cleaning
    mask: np.ndarray           # cleaned binary mask (uint8, full CAD resolution)
    area: int                  # pixels after cleaning
    bbox: tuple                # x0, y0, x1, y1 (exclusive) of cleaned mask, or None

    @property
    def visible(self) -> bool:
        return self.area > 0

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
        if area:
            ys, xs = np.nonzero(clean)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        regions.append(PartRegion(p["name"], p["value"], raw_px, clean, area, bbox))
    return regions
