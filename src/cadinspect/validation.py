"""Input validation: fail early, with an actionable message, before any heavy processing.

Policy for the real photo versus the CAD render
-----------------------------------------------
* Same pixel size                       -> used as is.
* Different size, same aspect ratio     -> resized proportionally (no distortion beyond the
  tolerance; default 1 %).
* Different aspect ratio (> tolerance)  -> **rejected**. Stretching would distort the geometry
  that the whole method relies on, and cropping/padding would silently shift the registration to
  something the code cannot know, so the photo has to be re-exported at the CAD field of view.
* Invalid or extremely small images    -> rejected (see ``min_image_side``).

``InputValidationError`` derives from ``ValueError`` so existing ``except ValueError`` code keeps
working.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


class InputValidationError(ValueError):
    """The supplied input cannot be processed (bad file, bad dimensions, incompatible images)."""


def _describe(a) -> str:
    return f"shape={getattr(a, 'shape', None)}, dtype={getattr(a, 'dtype', None)}"


def check_image(name: str, img, min_side: int, channels: int = 3) -> None:
    """Validate one image array (``channels`` = 3 for BGR images, 0 for 2-D label masks)."""
    if img is None:
        raise InputValidationError(f"{name}: no image was provided (None).")
    if not isinstance(img, np.ndarray):
        raise InputValidationError(f"{name}: expected a numpy array, got {type(img).__name__}.")
    if img.size == 0 or 0 in img.shape:
        raise InputValidationError(f"{name}: the image is empty ({_describe(img)}).")
    if channels == 3:
        if img.ndim != 3 or img.shape[2] != 3:
            raise InputValidationError(
                f"{name}: expected a 3-channel BGR image of shape (height, width, 3), got {_describe(img)}. "
                "Convert grayscale/BGRA images first (cadinspect.io_utils.read_color does this).")
        if img.dtype != np.uint8:
            raise InputValidationError(f"{name}: expected 8-bit pixel data (uint8), got {img.dtype}.")
    else:
        if img.ndim != 2:
            raise InputValidationError(f"{name}: expected a 2-D label image, got {_describe(img)}.")
        if not np.issubdtype(img.dtype, np.integer):
            raise InputValidationError(f"{name}: expected integer stencil values, got {img.dtype}.")
    h, w = img.shape[:2]
    if min(h, w) < min_side:
        raise InputValidationError(
            f"{name}: the image is too small ({w}x{h} px); both sides must be at least {min_side} px "
            f"(config 'min_image_side').")


def validate_inputs(real: np.ndarray, cad: np.ndarray, labels: np.ndarray,
                    aspect_tolerance: float, min_side: int) -> Dict:
    """Validate the three images of one inspection and describe their geometry.

    Returns an info dict (recorded in the report). Raises ``InputValidationError`` otherwise.
    """
    check_image("CAD render", cad, min_side)
    check_image("stencil mask", labels, min_side, channels=0)
    check_image("real photo", real, min_side)
    if labels.shape != cad.shape[:2]:
        raise InputValidationError(
            f"the stencil mask ({labels.shape[1]}x{labels.shape[0]}) and the CAD render "
            f"({cad.shape[1]}x{cad.shape[0]}) must have identical pixel dimensions.")
    H, W = cad.shape[:2]
    h, w = real.shape[:2]
    ar_cad, ar_real = W / H, w / h
    rel = abs(ar_real / ar_cad - 1.0)
    info = {"cad_aspect_ratio": round(ar_cad, 5), "real_aspect_ratio": round(ar_real, 5),
            "aspect_ratio_relative_difference": round(rel, 5), "aspect_ratio_tolerance": aspect_tolerance}
    if rel > aspect_tolerance:
        raise InputValidationError(
            f"the real photo's aspect ratio ({w}x{h} = {ar_real:.3f}) differs from the CAD render's "
            f"({W}x{H} = {ar_cad:.3f}) by {100 * rel:.1f} % (allowed: {100 * aspect_tolerance:.1f} %). "
            "Resizing would distort the geometry, and cropping or padding would shift the registration, "
            "so the photo is rejected. Provide a photo with the same field of view and aspect ratio as the "
            "CAD render.")
    return info
