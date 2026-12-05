"""Adversarial global-registration tests (rotation / translation / scale).

Synthetic scenes (fast, several seeds) and real photographs transformed on purpose. These live apart
from the five-image evaluation; nothing here is used to tune thresholds.

Convention: angles are counter-clockwise positive (cv2.getRotationMatrix2D). The alignment searches
+-5 deg (config ``global_rotation_max_deg``); scenarios beyond that are documented limits, and the
report must *flag* them (``rotation_at_search_bound``) instead of failing silently.

Individual part rotation is NOT global rotation: the synthetic scene turns every bolt head by a random
angle, and ``test_identity_has_no_spurious_global_rotation`` requires the global estimate to stay 0.
"""
import functools
import json
import os
from pathlib import Path

import pytest

from conftest import BASELINE_RECORDS, GROUND_TRUTH, NO_DATA, SAMPLE
from cadinspect.detector import ABSENT, NOT_VISIBLE, Config, inspect
from cadinspect.parts import extract_regions
from cadinspect.io_utils import read_color, read_label_mask, read_part_map
from synthetic import make_scene, transform

FULL = os.environ.get("CADINSPECT_FULL_STRESS") == "1"     # run every real-photo variant (about 15 runs)

# ----------------------------------------------------------------------------- synthetic scenes
# (scenario, angle, tx, ty, scale)
SYN_IN_BOUND = [
    ("rot +1", 1, 0, 0, 1.0), ("rot -1", -1, 0, 0, 1.0), ("rot +2", 2, 0, 0, 1.0), ("rot -2", -2, 0, 0, 1.0),
    ("rot +3", 3, 0, 0, 1.0), ("rot -3", -3, 0, 0, 1.0), ("rot +5 (at bound)", 5, 0, 0, 1.0),
    ("rot -5 (at bound)", -5, 0, 0, 1.0),
    ("rot +3 & shift(14,-10)", 3, 14, -10, 1.0), ("rot -3 & shift(-18,12)", -3, -18, 12, 1.0),
    ("rot +3 & scale 1.015", 3, 0, 0, 1.015), ("rot -3 & scale 0.985", -3, 0, 0, 0.985),
    ("rot +2 & shift & scale 1.02 (off-grid)", 2, 10, -8, 1.02),
    ("rot -2 & shift & scale 0.98 (off-grid)", -2, -12, 9, 0.98),
    ("shift only (20,-15)", 0, 20, -15, 1.0), ("scale only 1.03", 0, 0, 0, 1.03),
]
SYN_CASES = [(0, *c) for c in SYN_IN_BOUND] + [
    (1, "rot +3", 3, 0, 0, 1.0), (1, "rot -3 & shift(-18,12)", -3, -18, 12, 1.0),
    (2, "rot -3", -3, 0, 0, 1.0), (2, "rot +3 & scale 1.015", 3, 0, 0, 1.015)]
CFG = Config(work_size=1200)


@functools.lru_cache(maxsize=None)
def _scene(seed):
    real, cad, labels, parts, expected = make_scene(seed)
    pm = [{"name": p["Name"], "value": p["StencilValue"]} for p in parts]
    return real, cad, labels, pm, frozenset(expected)


@functools.lru_cache(maxsize=None)
def _identity_edge_ratios(seed):
    real, cad, labels, pm, _ = _scene(seed)
    return {p.name: p.edge_ratio for p in inspect(real, cad, labels, pm, CFG).parts if p.edge_ratio is not None}


@pytest.mark.parametrize("seed,name,ang,tx,ty,sc", SYN_CASES, ids=[f"s{c[0]}-{c[1]}" for c in SYN_CASES])
def test_synthetic_global_transform(seed, name, ang, tx, ty, sc):
    real, cad, labels, pm, expected = _scene(seed)
    res = inspect(transform(real, ang, tx, ty, sc), cad, labels, pm, CFG)
    absent = {p.name for p in res.parts if p.status == ABSENT}
    assert absent == set(expected), f"{name}: false ABSENT {sorted(absent - expected)}, missed {sorted(expected - absent)}"
    ga = res.info["global_alignment"]
    if abs(ang) >= 1:      # the estimate has the right sign and size
        assert abs(ga["rotation_deg"] - ang) <= 0.75, ga
    # improving the structural plate must not cost the small hardware: edge ratios stay close to the
    # un-transformed image (observed >= 0.99; 0.95 leaves room for interpolation noise)
    ident = _identity_edge_ratios(seed)
    small_present = [p for p in res.parts if p.edge_ratio is not None and p.name != "plate" and p.name not in expected]
    worst = min(p.edge_ratio / ident[p.name] for p in small_present)
    assert worst >= 0.95, f"small hardware degraded to {worst:.3f} of its un-transformed edge ratio"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_identity_has_no_spurious_global_rotation(seed):
    real, cad, labels, pm, expected = _scene(seed)
    res = inspect(real, cad, labels, pm, CFG)
    ga = res.info["global_alignment"]
    assert ga["rotation_deg"] == 0.0 and ga["rotation_accepted"] is False and ga["rotation_at_search_bound"] is False
    assert {p.name for p in res.parts if p.status == ABSENT} == set(expected)


def test_rotation_beyond_search_bound_is_flagged_not_silent():
    """+7 deg is outside the +-5 deg search. Detection is not guaranteed there (the plate is falsely
    reported ABSENT), so the alignment record must say the search saturated."""
    real, cad, labels, pm, _ = _scene(0)
    res = inspect(transform(real, 7), cad, labels, pm, CFG)
    ga = res.info["global_alignment"]
    assert ga["rotation_at_search_bound"] is True and abs(ga["rotation_deg"]) >= 5.0 - 1e-9


def test_in_bound_rotation_is_not_flagged():
    real, cad, labels, pm, _ = _scene(0)
    res = inspect(transform(real, -3, 5, 5), cad, labels, pm, CFG)
    assert res.info["global_alignment"]["rotation_at_search_bound"] is False


# ----------------------------------------------------------------------------- real photographs
_REAL_ALL = [
    ("AI_sample_CAD/BG_00.png", "rot +3", 3, 0, 0, 1.0),
    ("AI_sample_CAD/BG_00.png", "rot -3", -3, 0, 0, 1.0),
    ("AI_sample_CAD/BG_00.png", "rot +2 & shift(30,-20) & scale 1.015", 2, 30, -20, 1.015),
    ("AI_sample_CAD/BG_00_TestImage.png", "rot +3", 3, 0, 0, 1.0),
    ("AI_sample_CAD/BG_00_TestImage.png", "rot -3", -3, 0, 0, 1.0),
    ("AI_sample_CAD/BG_00_TestImage.png", "rot +2 & shift(30,-20) & scale 1.015", 2, 30, -20, 1.015),
    ("AI_sample_CAD/BG_00_TestImage2.png", "rot +3", 3, 0, 0, 1.0),
    ("AI_sample_CAD/BG_00_TestImage2.png", "rot -3", -3, 0, 0, 1.0),
    ("AI_sample_CAD/BG_00_TestImage2.png", "rot +2 & shift(30,-20) & scale 1.015", 2, 30, -20, 1.015),
    ("AI_sample_CAD/BG_00_TestImage3.png", "rot +3", 3, 0, 0, 1.0),
    ("AI_sample_CAD/BG_00_TestImage3.png", "rot -3", -3, 0, 0, 1.0),
    ("AI_sample_CAD/BG_00_TestImage3.png", "rot +2 & shift(30,-20) & scale 1.015", 2, 30, -20, 1.015),
    ("TestCase2/BG_00.png", "rot +3", 3, 0, 0, 1.0),
    ("TestCase2/BG_00.png", "rot -3", -3, 0, 0, 1.0),
    ("TestCase2/BG_00.png", "rot +2 & shift(30,-20) & scale 1.015", 2, 30, -20, 1.015),
]
# default run: a representative 7 of the 15 (every photo at least once, both rotation signs, and the
# combined rotation+shift+scale transform on two photos); CADINSPECT_FULL_STRESS=1 runs all 15.
_REAL_DEFAULT = [_REAL_ALL[i] for i in (0, 2, 4, 6, 11, 12, 13)]
REAL_CASES = _REAL_ALL if FULL else _REAL_DEFAULT


@functools.lru_cache(maxsize=None)
def _inputs(folder):
    """CAD, labels, part map and the (photo-independent) extracted regions, loaded once per sample."""
    d = SAMPLE / folder if folder else SAMPLE
    labels, pm = read_label_mask(d / "Mask_00_00.bmp"), read_part_map(d / "0000.json", "Mask_00_00.bmp")
    return read_color(d / "FG_00.png"), labels, pm, extract_regions(labels, pm, Config().min_area_frac)


@pytest.mark.skipif(not SAMPLE.exists(), reason=NO_DATA)
@pytest.mark.parametrize("key,variant,ang,tx,ty,sc", REAL_CASES,
                         ids=[f"{k.split('/')[0]}:{Path(k).stem}-{v.split(' ')[0]}{v.split(' ')[1]}{'+c' if '&' in v else ''}"
                              for k, v, *_ in REAL_CASES])
def test_real_photo_with_global_transform_keeps_ground_truth(key, variant, ang, tx, ty, sc):
    folder, fname = key.split("/")
    folder = "" if folder == "AI_sample_CAD" else folder
    cad, labels, pm, regions = _inputs(folder)
    gt = {k: v for k, v in json.loads(GROUND_TRUTH.read_text()).items() if not k.startswith("_")}
    base = json.loads(BASELINE_RECORDS.read_text())["records"][f"{key.split('/')[0]}/{Path(fname).stem}"]
    real = read_color((SAMPLE / folder / fname) if folder else (SAMPLE / fname))
    cfg = Config.from_dict(json.loads((Path(__file__).resolve().parents[1] / "config" / "default.json").read_text()))
    res = inspect(transform(real, ang, tx, ty, sc), cad, labels, pm, cfg, regions=regions)
    visible = [p for p in res.parts if p.status != NOT_VISIBLE]
    detected = {p.name for p in visible if p.status == ABSENT}
    assert detected == set(gt[key]["absent"]), f"{variant}: false ABSENT {sorted(detected - set(gt[key]['absent']))}"
    big = max(visible, key=lambda p: p.cad_visible_pixels)                    # structural part
    ratios = [p.edge_ratio / base[p.name]["edge_ratio"] for p in visible
              if p is not big and base[p.name]["edge_ratio"] and base[p.name]["edge_ratio"] > 0.3]
    assert min(ratios) >= 0.90, f"small hardware degraded to {min(ratios):.3f} of the original edge ratio"
    assert abs(res.info["global_alignment"]["rotation_deg"] - ang) <= 1.0     # includes the photo's own small tilt
    assert res.info["global_alignment"]["rotation_at_search_bound"] is False
