"""Tests: input handling + an end-to-end check on a synthetic scene.

The synthetic scene mimics the real problem: the "CAD render" and the
"photo" use different colours, the photo is noisy, slightly shifted and
blurred, and every bolt head is rotated by a random angle. One washer+bolt
pair is removed from the photo (painted with the plate colour) and one bolt
hole is left empty; the detector must report exactly those as ABSENT.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cadinspect.detector import ABSENT, NOT_VISIBLE, PRESENT, Config, inspect  # noqa: E402
from cadinspect.io_utils import discover_samples, read_label_mask, read_part_map  # noqa: E402
from cadinspect.parts import extract_regions, part_type_key  # noqa: E402


# --------------------------------------------------------------------------- helpers
def _hexagon(cx, cy, r, rot):
    a = np.deg2rad(rot) + np.arange(6) * np.pi / 3
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1).astype(np.int32)


def make_scene(seed=0, W=1200, H=900):
    rng = np.random.default_rng(seed)
    labels = np.zeros((H, W), np.int32)
    parts = [{"Name": "plate", "StencilValue": 1}]
    cv2.rectangle(labels, (200, 150), (1000, 750), 1, -1)
    centers = [(330, 280), (870, 280), (600, 450), (330, 620), (870, 620)]
    v = 2
    for i, (cx, cy) in enumerate(centers, 1):
        cv2.circle(labels, (cx, cy), 62, v, -1); parts.append({"Name": f"washer_{i}", "StencilValue": v}); v += 1
        cv2.fillPoly(labels, [_hexagon(cx, cy, 40, 0)], v); parts.append({"Name": f"bolt_{i}", "StencilValue": v}); v += 1
    parts.append({"Name": "hidden_nut", "StencilValue": 99})         # not in the mask at all

    # CAD render: flat dark-blue shading
    cad = np.zeros((H, W, 3), np.uint8)
    cad[labels == 1] = (110, 80, 40)
    for k in range(2, v):
        cad[labels == k] = (30, 30, 30) if k % 2 == 0 else (90, 90, 90)

    # Photo: grey plate on textured background, silver hardware, random bolt rotation
    real = rng.integers(150, 230, (H, W, 3)).astype(np.uint8)
    real = cv2.GaussianBlur(real, (0, 0), 3)
    cv2.rectangle(real, (200, 150), (1000, 750), (128, 128, 125), -1)
    missing_pair, empty_hole = 2, 5          # washer_2+bolt_2 removed, bolt_5 missing
    for i, (cx, cy) in enumerate(centers, 1):
        if i == missing_pair:
            continue
        cv2.circle(real, (cx, cy), 62, (185, 185, 180), -1)
        cv2.circle(real, (cx, cy), 62, (90, 90, 90), 2, cv2.LINE_AA)
        if i == empty_hole:
            cv2.circle(real, (cx, cy), 18, (40, 40, 40), -1)
            continue
        hexa = _hexagon(cx, cy, 40, rng.uniform(0, 60))
        cv2.fillPoly(real, [hexa], (215, 215, 212))
        cv2.polylines(real, [hexa], True, (70, 70, 70), 2, cv2.LINE_AA)
    real = real.astype(np.float32) + rng.normal(0, 6, real.shape)
    M = np.float32([[1, 0, 7], [0, 1, -5]])                          # residual misregistration
    real = cv2.warpAffine(np.clip(real, 0, 255).astype(np.uint8), M, (W, H), borderMode=cv2.BORDER_REFLECT)
    real = cv2.GaussianBlur(real, (0, 0), 1.0)
    expected_absent = {"washer_2", "bolt_2", "bolt_5"}
    return real, cad, labels, parts, expected_absent


# --------------------------------------------------------------------------- tests
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_synthetic_end_to_end(seed):
    real, cad, labels, parts, expected_absent = make_scene(seed)
    pm = [{"name": p["Name"], "value": p["StencilValue"]} for p in parts]
    res = inspect(real, cad, labels, pm, Config(work_size=1200))
    status = {p.name: p.status for p in res.parts}
    assert status["hidden_nut"] == NOT_VISIBLE
    assert {n for n, s in status.items() if s == ABSENT} == expected_absent
    assert all(status[n] == PRESENT for n in status if n not in expected_absent | {"hidden_nut"})


def test_real_image_size_mismatch_is_handled():
    real, cad, labels, parts, expected_absent = make_scene(0)
    pm = [{"name": p["Name"], "value": p["StencilValue"]} for p in parts]
    small = cv2.resize(real, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    res = inspect(small, cad, labels, pm, Config(work_size=1200))
    assert {p.name for p in res.parts if p.status == ABSENT} == expected_absent


def test_mask_seams_are_removed():
    labels = np.zeros((300, 300), np.int32)
    labels[50:150, 50:150] = 1
    labels[150, 50:150] = 7                  # 1-px seam, like rendering artefacts
    regions = extract_regions(labels, [{"name": "a", "value": 1}, {"name": "seam", "value": 7}], 1e-4)
    assert regions[0].visible and not regions[1].visible
    assert regions[1].raw_pixels == 100


def test_type_keys():
    assert part_type_key("Bolts_M8_4") == "bolts_m8"
    assert part_type_key("Bolts_M10_1") == "bolts_m10"
    assert part_type_key("Large_washer-2") == part_type_key("large_washer_5") == "large_washer"
    assert part_type_key("hex nut style 1 gradeab_iso-7_BRep_1.019") == "hex nut style 1 gradeab_iso-7_brep"


def test_mask_decoding_variants(tmp_path):
    lab = np.zeros((20, 20), np.uint8); lab[5:10, 5:10] = 3
    cv2.imwrite(str(tmp_path / "gray.png"), lab)
    rgb = np.zeros((20, 20, 3), np.uint8); rgb[..., 2] = lab            # value in red channel (BGR)
    cv2.imwrite(str(tmp_path / "red.bmp"), rgb)
    rep = np.repeat(lab[..., None], 3, 2)
    cv2.imwrite(str(tmp_path / "rep.png"), rep)
    for f in ("gray.png", "red.bmp", "rep.png"):
        assert np.array_equal(read_label_mask(tmp_path / f), lab.astype(np.int32))


def test_json_layouts(tmp_path):
    a = {"Mask_00_00.bmp": [{"NodeId": 0, "Name": "box", "StencilValue": 2}]}
    b = [{"Name": "box", "StencilValue": 2}]
    c = {"box": 2}
    for i, d in enumerate((a, b, c)):
        p = tmp_path / f"{i}.json"; p.write_text(json.dumps(d))
        assert read_part_map(p) == [{"name": "box", "value": 2}]


def test_discovery_both_conventions(tmp_path):
    img = np.zeros((10, 10, 3), np.uint8)
    d1 = tmp_path / "s1"; d1.mkdir()
    for n in ("BG_00.png", "BG_00_TestImage.png", "FG_00.png", "Mask_00_00.bmp"):
        cv2.imwrite(str(d1 / n), img)
    (d1 / "0000.json").write_text("[]")
    d2 = tmp_path / "s2"; d2.mkdir()
    for n in ("bracket_Real.jpeg", "bracket_CAD.png", "bracket_Mask.png"):
        cv2.imwrite(str(d2 / n), img)
    (d2 / "bracket_PartNamesToPixelMap.json").write_text("[]")
    s = {x.name: x for x in discover_samples(tmp_path)}
    assert [p.name for p in s["s1"].real_paths] == ["BG_00.png", "BG_00_TestImage.png"]
    assert s["s1"].cad_path.name == "FG_00.png" and s["s1"].mask_path.name == "Mask_00_00.bmp"
    assert s["s2"].real_paths[0].name == "bracket_Real.jpeg"
    assert s["s2"].cad_path.name == "bracket_CAD.png" and s["s2"].mask_path.name == "bracket_Mask.png"


SAMPLE = Path(__file__).resolve().parents[1] / "data" / "AI_sample_CAD"


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample data not copied into data/")
def test_sample_data_ground_truth():
    import subprocess
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "evaluate.py"), "--data", str(SAMPLE),
                        "--gt", str(root / "ground_truth" / "sample_ground_truth.json"),
                        "--out", str(root / "results" / "evaluation.md")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
