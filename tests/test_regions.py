"""Cropped part masks must behave exactly like the former full-frame masks."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cadinspect.detector import InspectionResult, PartResult  # noqa: E402
from cadinspect.parts import extract_regions  # noqa: E402


def _labels(seed=0, H=240, W=320):
    rng = np.random.default_rng(seed)
    lab = np.zeros((H, W), np.int32)
    for v in range(1, 6):                              # a few blobs at random places incl. touching the borders
        x, y = int(rng.integers(0, W - 40)), int(rng.integers(0, H - 40))
        w, h = int(rng.integers(20, 120)), int(rng.integers(20, 100))
        lab[y:y + h, x:x + w] = v
    return lab


def _reference_full(labels, value):
    """Straightforward full-frame cleaning (what the pre-optimisation code stored)."""
    raw = (labels == value).astype(np.uint8)
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    min_area = max(20, int(1e-4 * labels.size))
    out = np.zeros_like(raw)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 1
    return out


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_cropped_region_equals_full_frame_mask(seed):
    labels = _labels(seed)
    pm = [{"name": f"p{v}", "value": v} for v in range(1, 6)] + [{"name": "absent", "value": 77}]
    regions = extract_regions(labels, pm, 1e-4)
    for reg in regions:
        ref = _reference_full(labels, reg.value)
        assert reg.area == int(ref.sum())
        assert np.array_equal(reg.full_mask(), ref)
        assert reg.full_size == labels.size
        for size in [(320, 240), (160, 120), (97, 61), (640, 480)]:
            for interp in (cv2.INTER_NEAREST, cv2.INTER_AREA):
                got = reg.resized(size, interp, value=255)
                exp = cv2.resize(ref * 255, size, interpolation=interp)
                assert np.array_equal(got, exp), (reg.name, size, interp)
        for win in [(0, 0, 320, 240), (10, 5, 90, 70), (250, 200, 320, 240), (-20, -20, 40, 40),
                    (100, 100, 100, 100), (300, 0, 330, 300), (0, 0, 1, 1)]:
            x0, y0, x1, y1 = win
            assert np.array_equal(reg.window(*win), ref[max(0, y0):y1, max(0, x0):x1]), (reg.name, win)


def test_bbox_offsets_and_storage_are_cropped():
    labels = np.zeros((1000, 1000), np.int32)
    labels[700:760, 810:900] = 4                       # one small part far from the origin
    (reg,) = extract_regions(labels, [{"name": "a", "value": 4}], 1e-6)
    assert reg.bbox == (810, 700, 900, 760)
    assert reg.mask.shape == (60, 90)                  # stored cropped, not 1000x1000
    assert reg.mask.nbytes == 60 * 90
    assert reg.full_mask()[700:760, 810:900].all() and reg.full_mask().sum() == 60 * 90


def test_invisible_part_has_empty_storage():
    labels = np.zeros((100, 100), np.int32)
    labels[5, 5] = 3                                    # one stray pixel: removed by cleaning
    (reg,) = extract_regions(labels, [{"name": "seam", "value": 3}], 1e-4)
    assert not reg.visible and reg.bbox is None and reg.mask.size == 0
    assert reg.raw_pixels == 1
    assert reg.full_mask().sum() == 0 and reg.window(0, 0, 50, 50).shape == (50, 50)
    assert reg.resized((10, 10)).sum() == 0


def test_region_memory_scales_with_part_size_not_frame_size():
    H, W = 3000, 4000
    labels = np.zeros((H, W), np.int32)
    parts = []
    for v in range(1, 33):                              # 32 small parts, like the real assembly
        y, x = 50 + (v % 8) * 300, 100 + (v // 8) * 900
        labels[y:y + 80, x:x + 80] = v
        parts.append({"name": f"p{v}", "value": v})
    regions = extract_regions(labels, parts, 2e-5)
    stored = sum(r.mask.nbytes for r in regions)
    assert stored < 0.01 * 32 * H * W                  # < 1 % of what full-frame masks would need


def test_release_images_drops_image_sized_data_but_keeps_parts():
    labels = _labels(0)
    regions = extract_regions(labels, [{"name": "p1", "value": 1}], 1e-4)
    part = PartResult("p1", 1, "p", "PRESENT", 1.0, "", 10, 10, None)
    res = InspectionResult([part], regions, np.zeros((240, 320, 3), np.uint8), {"x": 1})
    res.release_images()
    assert res.regions == [] and res.real_aligned is None
    assert res.parts[0].name == "p1" and res.counts()["PRESENT"] == 1 and res.info == {"x": 1}


def test_precomputed_regions_give_identical_results_and_are_not_modified():
    from cadinspect.detector import Config, inspect
    from synthetic import make_scene
    real, cad, labels, parts, _ = make_scene(0)
    pm = [{"name": p["Name"], "value": p["StencilValue"]} for p in parts]
    cfg = Config(work_size=1200)
    shared = extract_regions(labels, pm, cfg.min_area_frac)
    snapshot = [(r.bbox, r.area, r.mask.copy()) for r in shared]
    a = inspect(real, cad, labels, pm, cfg)                      # computes its own regions
    b = inspect(real, cad, labels, pm, cfg, regions=shared)      # reuses the shared ones
    c = inspect(real, cad, labels, pm, cfg, regions=shared)      # ...and again (second photo of the same CAD)
    assert [p.to_dict() for p in a.parts] == [p.to_dict() for p in b.parts] == [p.to_dict() for p in c.parts]
    b.release_images()                                           # releasing one result must not affect the shared list
    assert len(shared) == len(snapshot)
    for r, (bbox, area, mask) in zip(shared, snapshot):
        assert r.bbox == bbox and r.area == area and np.array_equal(r.mask, mask)
