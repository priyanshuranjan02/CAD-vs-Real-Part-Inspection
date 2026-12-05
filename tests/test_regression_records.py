"""Frozen regression: every one of the 160 part records of the five original photographs.

tests/baseline_records.json was captured from the ORIGINAL submission's shipped results. Any change
to classification status fails this test. Numeric scores must match to 2e-4 (the reports store 4
decimals); if a deliberate algorithm change moves a score, that must be justified in the changelog,
not hidden by re-generating the snapshot.
"""
import json

import pytest

from conftest import BASELINE_RECORDS, NO_DATA, ROOT, SAMPLE
from cadinspect.detector import Config
from cadinspect.parts import extract_regions
from cadinspect.io_utils import discover_samples, read_color, read_label_mask, read_part_map

NUMERIC = ["presence_score", "edge_support", "edge_ratio", "peer_distance", "n_peers", "dx_px", "dy_px", "rot_deg"]


def shipped_config():
    return Config.from_dict(json.loads((ROOT / "config" / "default.json").read_text()))


@pytest.mark.skipif(not SAMPLE.exists(), reason=NO_DATA)
def test_all_160_original_records_unchanged(cached_inspect):
    snap = json.loads(BASELINE_RECORDS.read_text())["records"]
    cfg = shipped_config()
    compared = 0
    problems = []
    for s in discover_samples(SAMPLE):
        cad, labels = read_color(s.cad_path), read_label_mask(s.mask_path)
        pm = read_part_map(s.json_path, s.mask_path.name)
        regions = extract_regions(labels, pm, cfg.min_area_frac)
        for rp in s.real_paths:
            key = f"{s.name}/{rp.stem}"
            if key not in snap:
                continue
            res = cached_inspect(read_color(rp), cad, labels, pm, cfg, regions=regions)
            assert {p.name for p in res.parts} == set(snap[key]) and len(res.parts) == len(snap[key]), \
                f"{key}: set of parts changed"
            for p in res.parts:
                new, old = p.to_dict(), snap[key][p.name]
                compared += 1
                if new["status"] != old["status"]:
                    problems.append(f"{key}/{p.name}: STATUS {old['status']} -> {new['status']}")
                for f in NUMERIC:
                    a, b = old[f], new[f]
                    if (a is None) != (b is None) or (a is not None and abs(a - b) > 2e-4):
                        problems.append(f"{key}/{p.name}: {f} {a} -> {b}")
    assert compared == 160, f"expected 160 records, compared {compared}"
    assert not problems, "\n".join(problems)
