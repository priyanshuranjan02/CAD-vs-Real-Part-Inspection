"""Dataset discovery and loading.

Supports two naming conventions:

1. The convention described in the assignment brief::

       <id>_Real.jpeg   <id>_CAD.png   <id>_Mask.png   <id>_PartNamesToPixelMap.json

2. The convention used in the shared sample folder::

       BG_00*.png  (real photo(s))   FG_00.png (CAD render)
       Mask_00_00.bmp (stencil mask) 0000.json (part -> stencil value)

Any number of real images may share one CAD render / mask (e.g. BG_00.png,
BG_00_TestImage.png, ...). Each real image is inspected independently.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .validation import InputValidationError

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Sample:
    """One CAD reference (render + mask + part list) and the real photos to check."""
    name: str
    cad_path: Path
    mask_path: Path
    json_path: Path
    real_paths: List[Path] = field(default_factory=list)


def _images(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)


def _pick(paths: List[Path], patterns: List[str]) -> List[Path]:
    out = []
    for p in paths:
        stem = p.stem.lower()
        if any(re.search(pat, stem) for pat in patterns):
            out.append(p)
    return out


def discover_samples(root: Path) -> List[Sample]:
    """Recursively find every folder that contains a CAD render, a mask and a part json."""
    root = Path(root)
    folders = [root] + sorted(p for p in root.rglob("*") if p.is_dir())
    samples: List[Sample] = []
    for folder in folders:
        imgs = _images(folder)
        jsons = sorted(folder.glob("*.json"))
        if not imgs or not jsons:
            continue
        masks = _pick(imgs, [r"mask"])
        cads = _pick(imgs, [r"_cad$", r"^cad", r"^fg[_\d]", r"^fg$"])
        reals = _pick(imgs, [r"_real", r"^real", r"^bg[_\d]", r"^bg$"])
        reals = [p for p in reals if p not in masks and p not in cads]
        if not (masks and cads and reals):
            continue
        js = [j for j in jsons if "partnames" in j.stem.lower()] or jsons
        name = folder.name if folder != root else root.name
        samples.append(Sample(name=name, cad_path=cads[0], mask_path=masks[0],
                              json_path=js[0], real_paths=reals))
    return samples


def _imread_checked(path: Path, what: str) -> np.ndarray:
    """cv2.imread with errors that say what is actually wrong."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{what} file not found: {path}")
    if path.stat().st_size == 0:
        raise InputValidationError(f"{what} file is empty (0 bytes): {path}")
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise InputValidationError(
            f"{what} file cannot be decoded as an image (corrupt, truncated or unsupported format): {path}")
    return img


def read_color(path: Path) -> np.ndarray:
    """Read an image as 8-bit BGR (alpha composited over black if present)."""
    img = _imread_checked(path, "Image")
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[..., 3:4].astype(np.float32) / 255.0
        return (img[..., :3].astype(np.float32) * a).astype(np.uint8)
    return img[..., :3]


def read_label_mask(path: Path) -> np.ndarray:
    """Decode the stencil mask into a 2-D integer label image.

    The stencil value can be stored in a single-channel image, replicated in
    all channels, or written into just one colour channel (the sample data
    stores it in the red channel of a 24-bit BMP). Packed RGB ids are also
    handled as a fallback.
    """
    m = _imread_checked(path, "Mask")
    if m.ndim == 2:
        return m.astype(np.int32)
    m = m[..., :3].astype(np.int32)  # B, G, R
    b, g, r = m[..., 0], m[..., 1], m[..., 2]
    if np.array_equal(b, g) and np.array_equal(g, r):
        return r
    nonzero = [c for c in (r, g, b) if c.any()]
    if len(nonzero) == 1:
        return nonzero[0]
    return r + 256 * g + 65536 * b


def read_part_map(path: Path, mask_name: Optional[str] = None) -> List[Dict]:
    """Return a list of {"name": str, "value": int} from the part json.

    Accepted layouts:
      {"<mask file>": [{"Name": .., "StencilValue": ..}, ...]}
      [{"Name": .., "StencilValue": ..}, ...]
      {"<part name>": <pixel value>, ...}
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise InputValidationError(f"Part-map json is not valid JSON ({e}): {path}") from e
    except UnicodeDecodeError as e:
        raise InputValidationError(f"Part-map json is not valid UTF-8 text ({e.reason}): {path}") from e
    entries = None
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        lists = {k: v for k, v in data.items() if isinstance(v, list)}
        if lists:
            if mask_name and mask_name in lists:
                entries = lists[mask_name]
            else:
                entries = [e for v in lists.values() for e in v]
        elif all(isinstance(v, (int, float)) for v in data.values()):
            entries = [{"Name": k, "StencilValue": int(v)} for k, v in data.items()]
    if entries is None:
        raise InputValidationError(f"Unrecognised part-map json layout: {path}")
    parts = []
    for e in entries:
        name = e.get("Name") or e.get("name") or e.get("PartName")
        val = e.get("StencilValue", e.get("value", e.get("PixelValue")))
        if name is None or val is None:
            continue
        parts.append({"name": str(name), "value": int(val)})
    return parts
