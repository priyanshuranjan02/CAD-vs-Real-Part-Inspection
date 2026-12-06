"""Stage 6 JSON, CSV, HTML, batch, and supplied-data reporting contracts."""
import csv
import json
from pathlib import Path

import pytest

from cadinspect.detector import ABSENT, NOT_VISIBLE, PRESENT, InspectionResult, PartResult
from cadinspect.io_utils import discover_samples, read_color, read_label_mask, read_part_map
from cadinspect.parts import extract_regions
from cadinspect.pipeline import run
from cadinspect.report import FIELDS, write_csv, write_html, write_json


LEGACY_FIELDS = ["stencil_value", "name", "status", "presence_score", "edge_support", "edge_ratio",
                 "peer_distance", "n_peers", "dx_px", "dy_px", "rot_deg", "cad_visible_pixels",
                 "cad_raw_pixels", "reason"]


def _result():
    p = PartResult("missing", 1, "bolt", ABSENT, 0.01, "weak edges", 50, 50, None,
                   contour_coverage=0.98, evidence="strong_absence", needs_review=False,
                   review_reasons=[], outline_support=0.0, sector_ratios=[0.0, 0.0, None])
    return InspectionResult([p], [], None, {"edge_reference": 0.5})


def test_json_contains_review_summary_and_per_part_evidence(tmp_path):
    path = tmp_path / "report.json"
    data = write_json(_result(), path, {"sample": "s"})
    loaded = json.loads(path.read_text())
    assert data == loaded
    assert loaded["summary"] == {PRESENT: 0, ABSENT: 1, NOT_VISIBLE: 0}
    assert loaded["review_summary"] == {PRESENT: 0, ABSENT: 0, NOT_VISIBLE: 0}
    assert loaded["needs_review_parts"] == []
    assert loaded["parts"][0]["evidence"] == "strong_absence"
    assert loaded["parts"][0]["sector_ratios"] == [0.0, 0.0, None]


def test_csv_preserves_legacy_columns_and_appends_stage6_fields(tmp_path):
    path = tmp_path / "report.csv"
    write_csv(_result(), path)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames[:len(LEGACY_FIELDS)] == LEGACY_FIELDS
        assert reader.fieldnames == FIELDS
        row = next(reader)
    assert row["evidence"] == "strong_absence"
    assert row["needs_review"] == "False"
    assert row["review_reasons"] == ""
    assert json.loads(row["sector_ratios"]) == [0.0, 0.0, None]


def test_html_displays_evidence_review_reasons_coverage_and_sectors(tmp_path):
    res = _result()
    res.parts[0].needs_review = True
    res.parts[0].evidence = "possible_occlusion"
    res.parts[0].review_reasons = ["outline sectors partly supported"]
    path = tmp_path / "index.html"
    write_html([{"sample": "s", "real_name": "photo.png", "anchor": "s_photo", "rel_dir": ".",
                 "files": {"1_present": "a.jpg", "2_absent": "b.jpg", "3_overview": "c.jpg"},
                 "result": res}], path)
    html = path.read_text()
    for text in ("possible occlusion", "review", "outline sectors partly supported", "98.0%", "[0.0,0.0,null]"):
        assert text in html


def test_empty_batch_summary_keeps_legacy_and_stage6_headers(tmp_path):
    run([], tmp_path / "out", html=False, verbose=False)
    with (tmp_path / "out" / "summary.csv").open(newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == ["sample", "real_image", "present", "absent", "not_visible",
                                       "absent_parts", "needs_review", "needs_review_parts"]
    assert json.loads((tmp_path / "out" / "summary.json").read_text()) == []


def test_populated_batch_summary_appends_review_fields(tmp_path, monkeypatch):
    import cadinspect.pipeline as pipeline

    res = _result()
    monkeypatch.setattr(pipeline, "run_sample", lambda *args, **kwargs: [
        {"sample": "s", "real_name": "photo.png", "result": res}
    ])
    run([object()], tmp_path / "out", html=False, verbose=False)
    with (tmp_path / "out" / "summary.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["sample", "real_image", "present", "absent", "not_visible",
                                     "absent_parts", "needs_review", "needs_review_parts"]
        row = next(reader)
    assert row["absent"] == "1" and row["needs_review"] == "0"
    assert row["needs_review_parts"] == ""


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "data" / "AI_sample_CAD").exists(),
                    reason="sample data not copied into data/ (see data/README.md)")
def test_real_data_evidence_snapshot(cached_inspect):
    root = Path(__file__).resolve().parents[1] / "data" / "AI_sample_CAD"
    from cadinspect.detector import Config, inspect

    visible, counts = [], {PRESENT: 0, ABSENT: 0, NOT_VISIBLE: 0}
    for sample in discover_samples(root):
        cad = read_color(sample.cad_path)
        labels = read_label_mask(sample.mask_path)
        parts = read_part_map(sample.json_path, sample.mask_path.name)
        regions = extract_regions(labels, parts, Config().min_area_frac)
        for photo in sample.real_paths:
            res = cached_inspect(read_color(photo), cad, labels, parts, Config(), regions=regions)
            for p in res.parts:
                counts[p.status] += 1
                if p.status != NOT_VISIBLE:
                    visible.append(p)
                else:
                    assert not p.needs_review
    assert len(visible) == 64
    assert counts[PRESENT] == 59 and counts[ABSENT] == 5
    assert any(p.status == ABSENT and p.evidence == "strong_absence" and not p.needs_review for p in visible)
