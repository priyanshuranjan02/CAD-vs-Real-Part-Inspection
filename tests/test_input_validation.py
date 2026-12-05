"""Input validation: aspect ratio, invalid/tiny images, empty/corrupt files, batch behaviour.

Policy (see src/cadinspect/validation.py): same aspect ratio (within 1 %) -> resized proportionally;
different aspect ratio -> rejected with a clear message; invalid/tiny/corrupt input -> rejected before
any processing. No padding is ever applied.
"""
import json
import os
from functools import lru_cache

import cv2
import numpy as np
import pytest

import inspect_parts
from cadinspect.detector import ABSENT, Config, inspect
from cadinspect.io_utils import discover_samples, read_color, read_label_mask, read_part_map
from cadinspect.pipeline import run
from cadinspect.validation import InputValidationError
from synthetic import make_scene, write_sample_files

CFG = Config(work_size=1200)


@lru_cache(maxsize=None)
def _scene():
    real, cad, labels, parts, expected = make_scene(0)
    pm = [{"name": p["Name"], "value": p["StencilValue"]} for p in parts]
    return real, cad, labels, pm, frozenset(expected)


def _absent(res):
    return {p.name for p in res.parts if p.status == ABSENT}


# --------------------------------------------------------------------------- aspect ratio
@pytest.mark.parametrize("scale", [0.6, 1.5])
def test_same_aspect_ratio_different_resolution_is_resized_proportionally(scale):
    real, cad, labels, pm, expected = _scene()
    img = cv2.resize(real, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    res = inspect(img, cad, labels, pm, CFG)
    assert _absent(res) == set(expected)
    assert res.info["real_resized_to_cad"] is True
    assert res.info["input_geometry"]["aspect_ratio_relative_difference"] < 1e-3


def test_aspect_ratio_within_tolerance_is_accepted():
    real, cad, labels, pm, expected = _scene()
    img = cv2.resize(real, (1200, 905))                 # 0.55 % off the CAD aspect ratio (< 1 %)
    res = inspect(img, cad, labels, pm, CFG)
    g = res.info["input_geometry"]
    assert 0.004 < g["aspect_ratio_relative_difference"] < 0.01
    assert _absent(res) == set(expected)


@pytest.mark.parametrize("size,label", [((1200, 912), "1.3 % off"), ((1200, 675), "16:9 crop"),
                                         ((900, 1200), "portrait"), ((900, 900), "square")])
def test_incompatible_aspect_ratio_is_rejected_with_clear_message(size, label):
    real, cad, labels, pm, _ = _scene()
    img = cv2.resize(real, size)
    with pytest.raises(InputValidationError) as e:
        inspect(img, cad, labels, pm, CFG)
    msg = str(e.value)
    assert "aspect ratio" in msg and "1.333" in msg and f"{size[0]}x{size[1]}" in msg
    assert "rejected" in msg and "padd" in msg          # explains that padding/cropping is deliberately not done


def test_aspect_tolerance_is_configurable():
    real, cad, labels, pm, _ = _scene()
    img = cv2.resize(real, (1200, 912))
    res = inspect(img, cad, labels, pm, Config(work_size=1200, aspect_ratio_tolerance=0.05))
    assert res.info["input_geometry"]["aspect_ratio_tolerance"] == 0.05


# --------------------------------------------------------------------------- invalid dimensions / types
@pytest.mark.parametrize("make,match", [
    (lambda r: np.zeros((0, 1200, 3), np.uint8), "empty"),
    (lambda r: np.zeros((900, 0, 3), np.uint8), "empty"),
    (lambda r: np.zeros((1, 1, 3), np.uint8), "too small"),
    (lambda r: np.zeros((30, 40, 3), np.uint8), "too small"),
    (lambda r: cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), "3-channel"),
    (lambda r: cv2.cvtColor(r, cv2.COLOR_BGR2BGRA), "3-channel"),
    (lambda r: r.astype(np.float32), "uint8"),
    (lambda r: None, "None"),
    (lambda r: r.tolist(), "numpy array"),
], ids=["zero-height", "zero-width", "1x1", "40x30", "grayscale", "bgra", "float32", "None", "list"])
def test_invalid_real_image_is_rejected_before_processing(make, match):
    real, cad, labels, pm, _ = _scene()
    with pytest.raises(InputValidationError, match=match):
        inspect(make(real), cad, labels, pm, CFG)


def test_mask_and_cad_problems_are_rejected():
    real, cad, labels, pm, _ = _scene()
    with pytest.raises(InputValidationError, match="identical pixel dimensions"):
        inspect(real, cad, labels[:-10], pm, CFG)
    with pytest.raises(InputValidationError, match="2-D label image"):
        inspect(real, cad, np.stack([labels] * 3, -1), pm, CFG)
    with pytest.raises(InputValidationError, match="integer stencil"):
        inspect(real, cad, labels.astype(np.float32), pm, CFG)
    with pytest.raises(InputValidationError, match="CAD render"):
        inspect(real, np.zeros((0, 0, 3), np.uint8), labels, pm, CFG)


def test_validation_error_is_a_value_error():
    assert issubclass(InputValidationError, ValueError)          # existing `except ValueError` code keeps working


# --------------------------------------------------------------------------- empty / corrupt files
def test_missing_empty_and_corrupt_files(tmp_path):
    real, *_ = _scene()
    ok = tmp_path / "ok.png"
    cv2.imwrite(str(ok), real)
    png = ok.read_bytes()
    (tmp_path / "empty.png").write_bytes(b"")
    (tmp_path / "garbage.png").write_bytes(os.urandom(4000))
    (tmp_path / "truncated.png").write_bytes(png[: len(png) // 2])
    (tmp_path / "text.png").write_text("this is not an image")
    assert read_color(ok).shape == real.shape
    with pytest.raises(FileNotFoundError, match="not found"):
        read_color(tmp_path / "nope.png")                         # missing is distinct from corrupt
    with pytest.raises(InputValidationError, match="empty"):
        read_color(tmp_path / "empty.png")
    for name in ("garbage.png", "truncated.png", "text.png"):
        with pytest.raises(InputValidationError, match="cannot be decoded"):
            read_color(tmp_path / name)
        with pytest.raises(InputValidationError, match="cannot be decoded"):
            read_label_mask(tmp_path / name)


def test_corrupt_part_json_names_the_file(tmp_path):
    (tmp_path / "bad.json").write_text("{not json")
    (tmp_path / "weird.json").write_text('"a string"')
    (tmp_path / "bytes.json").write_bytes(b"\xff\xfe\x00garbage")
    for name, match in (("bad.json", "not valid JSON"), ("weird.json", "Unrecognised"), ("bytes.json", "UTF-8")):
        with pytest.raises(InputValidationError, match=match) as e:
            read_part_map(tmp_path / name)
        assert name in str(e.value)


# --------------------------------------------------------------------------- batch behaviour
def test_pipeline_skips_bad_photos_reports_them_and_continues(tmp_path):
    sample_dir = tmp_path / "s1"
    expected = write_sample_files(sample_dir)                                   # BG_00.png: valid
    (sample_dir / "BG_01_corrupt.png").write_bytes(os.urandom(3000))
    cv2.imwrite(str(sample_dir / "BG_02_wrongAR.png"), cv2.resize(_scene()[0], (1200, 675)))
    samples = discover_samples(sample_dir)
    out = tmp_path / "out"
    failures = []
    entries = run(samples, out, CFG, failures=failures, verbose=False)
    assert [e["real_name"] for e in entries] == ["BG_00.png"]
    assert {p.name for p in entries[0]["result"].parts if p.status == ABSENT} == set(expected)
    assert sorted(f["real_image"].split(os.sep)[-1] for f in failures) == ["BG_01_corrupt.png", "BG_02_wrongAR.png"]
    reasons = {f["real_image"].split(os.sep)[-1]: f["error"] for f in failures}
    assert "cannot be decoded" in reasons["BG_01_corrupt.png"] and "aspect ratio" in reasons["BG_02_wrongAR.png"]
    assert len(json.loads((out / "summary.json").read_text())) == 1             # failed photos are not reported as results
    with pytest.raises(InputValidationError):                                    # library default: raise, never swallow
        run(samples, tmp_path / "out2", CFG, verbose=False)


def test_cli_reports_invalid_inputs_and_exits_with_code_2(tmp_path, capsys):
    s = tmp_path / "bad"
    write_sample_files(s)
    (s / "BG_00.png").write_bytes(b"")                                          # the only photo is empty
    cv2.imwrite(str(s / "BG_01_tiny.png"), np.zeros((20, 30, 3), np.uint8))
    broken_cad = tmp_path / "broken_cad"
    write_sample_files(broken_cad)
    (broken_cad / "FG_00.png").write_bytes(os.urandom(500))                     # unusable CAD render: whole sample skipped
    out = tmp_path / "res"
    rc = inspect_parts.main(["--data", str(tmp_path), "--out", str(out)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "SKIPPED BG_00.png" in err and "empty" in err and "too small" in err and "cannot be decoded" in err
    skipped = json.loads((out / "skipped_inputs.json").read_text())
    assert len(skipped) == 3 and any(f["real_image"] is None for f in skipped)   # the CAD failure is sample-level
    assert not (out / "index.html").exists()                                     # nothing was processed
