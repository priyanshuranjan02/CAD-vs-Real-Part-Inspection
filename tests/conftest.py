"""Shared pytest configuration.

* Puts ``src/``, the repo root (for evaluate.py) and ``tests/`` on sys.path.
* ``protect_delivered_artifacts`` (autouse, session) fails the run if any test modified the
  shipped results, the dataset, the ground-truth labels or the config. Tests must write to
  ``tmp_path`` only.
* ``cached_inspect`` runs each (photo, config) pair through the detector once per session and
  shares the result between the evaluation test and the frozen-record regression test.
"""
import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cadinspect.detector import inspect as _inspect  # noqa: E402

SAMPLE = ROOT / "data" / "AI_sample_CAD"
GROUND_TRUTH = ROOT / "ground_truth" / "sample_ground_truth.json"
BASELINE_RECORDS = Path(__file__).resolve().parent / "baseline_records.json"
NO_DATA = "sample data not found in data/AI_sample_CAD (see data/README.md); these tests need it"


def _digest(root: Path):
    if not root.exists():
        return None
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(f.relative_to(root).as_posix().encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


@pytest.fixture(scope="session", autouse=True)
def protect_delivered_artifacts():
    guarded = {"results/": ROOT / "results", "data/": ROOT / "data",
               "ground_truth/": ROOT / "ground_truth", "config/": ROOT / "config"}
    before = {k: _digest(v) for k, v in guarded.items()}
    yield
    changed = [k for k, v in guarded.items() if _digest(v) != before[k]]
    assert not changed, f"the test run modified delivered artefacts: {changed} (tests must write to tmp_path only)"


class CachedInspect:
    """Drop-in for ``cadinspect.inspect`` that memoises per (photo bytes, config)."""

    def __init__(self):
        self.cache, self.calls = {}, 0

    def __call__(self, real, cad, labels, part_map, cfg, regions=None):
        key = (hashlib.md5(real.tobytes()).hexdigest(), repr(cfg))
        if key not in self.cache:
            res = _inspect(real, cad, labels, part_map, cfg, regions=regions)
            res.release_images()            # only parts/info are needed by the callers
            self.cache[key] = res
            self.calls += 1
        return self.cache[key]


@pytest.fixture(scope="session")
def cached_inspect():
    return CachedInspect()
