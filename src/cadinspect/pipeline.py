"""High-level pipeline: discover -> inspect -> visualise -> report."""
from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from .detector import ABSENT, NOT_VISIBLE, PRESENT, Config, inspect
from .parts import extract_regions
from .io_utils import Sample, discover_samples, read_color, read_label_mask, read_part_map
from .report import write_csv, write_html, write_json
from .validation import InputValidationError
from .visualize import render_all


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", s).strip("_")


_INPUT_ERRORS = (InputValidationError, FileNotFoundError)
SUMMARY_FIELDS = ["sample", "real_image", "present", "absent", "not_visible", "absent_parts",
                  "needs_review", "needs_review_parts"]


def _record_failure(failures: Optional[List[Dict]], sample: Sample, real: Optional[Path], err: Exception) -> None:
    """Re-raise unless the caller collects failures; then report loudly and let the batch continue."""
    if failures is None:
        raise err
    failures.append({"sample": sample.name, "real_image": str(real) if real else None,
                     "error": str(err), "error_type": type(err).__name__})
    print(f"[{sample.name}] SKIPPED {real.name if real else 'sample'}: {err}", file=sys.stderr)


def run_sample(sample: Sample, out_root: Path, cfg: Config, verbose: bool = True,
               failures: Optional[List[Dict]] = None) -> List[Dict]:
    """Inspect every real photo of one sample.

    Unusable inputs raise ``InputValidationError`` / ``FileNotFoundError``; if ``failures`` is a list
    they are instead appended to it (with the reason) and processing continues with the next photo.
    """
    try:
        cad = read_color(sample.cad_path)
        labels = read_label_mask(sample.mask_path)
        part_map = read_part_map(sample.json_path, sample.mask_path.name)
        if labels.shape != cad.shape[:2]:
            raise InputValidationError(
                f"the stencil mask {labels.shape[::-1]} and the CAD render {cad.shape[1::-1]} "
                "must have identical pixel dimensions (width, height)")
    except _INPUT_ERRORS as e:
        _record_failure(failures, sample, None, e)
        return []
    entries = []
    regions = extract_regions(labels, part_map, cfg.min_area_frac)   # same for every photo of this CAD
    for rp in sample.real_paths:
        t0 = time.time()
        try:
            res = inspect(read_color(rp), cad, labels, part_map, cfg, regions=regions)
        except _INPUT_ERRORS as e:
            _record_failure(failures, sample, rp, e)
            continue
        out_dir = out_root / _slug(sample.name) / _slug(rp.stem)
        out_dir.mkdir(parents=True, exist_ok=True)
        files = render_all(res, cad, out_dir, rp.name, large_frac=cfg.large_part_frac)
        meta = {"sample": sample.name, "real_image": str(rp), "cad_image": str(sample.cad_path),
                "mask_image": str(sample.mask_path), "part_json": str(sample.json_path),
                "seconds": round(time.time() - t0, 2)}
        write_json(res, out_dir / "report.json", meta)
        write_csv(res, out_dir / "report.csv")
        res.release_images()        # figures + reports are written; free the image-sized data
        c = res.counts()
        if verbose:
            absent = [p.name for p in res.parts if p.status == ABSENT]
            print(f"[{sample.name}] {rp.name}: present={c[PRESENT]} absent={c[ABSENT]} "
                  f"not_visible={c[NOT_VISIBLE]} ({meta['seconds']}s)"
                  + (f"\n      ABSENT -> {absent}" if absent else ""))
        entries.append({"sample": sample.name, "real_name": rp.name, "result": res, "files": files,
                        "out_dir": out_dir, "anchor": _slug(sample.name + "_" + rp.stem)})
    return entries


def run(samples: List[Sample], out_root: Path, cfg: Optional[Config] = None, html: bool = True,
        verbose: bool = True, failures: Optional[List[Dict]] = None) -> List[Dict]:
    cfg = cfg or Config()
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    entries: List[Dict] = []
    for s in samples:
        entries += run_sample(s, out_root, cfg, verbose, failures)
    # batch summary
    rows = []
    for e in entries:
        c = e["result"].counts()
        rows.append({"sample": e["sample"], "real_image": e["real_name"], "present": c[PRESENT],
                     "absent": c[ABSENT], "not_visible": c[NOT_VISIBLE],
                     "absent_parts": "; ".join(p.name for p in e["result"].parts if p.status == ABSENT),
                     # uncertainty metadata, appended after the original columns
                     "needs_review": sum(e["result"].review_counts().values()),
                     "needs_review_parts": "; ".join(p.name for p in e["result"].parts if p.needs_review)})
    with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader(); w.writerows(rows)
    (out_root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if html and entries:
        for e in entries:
            e["rel_dir"] = e["out_dir"].relative_to(out_root).as_posix()
        write_html(entries, out_root / "index.html")
    return entries


def run_folder(data_root: Path, out_root: Path, cfg: Optional[Config] = None, **kw) -> List[Dict]:  # kw: html, verbose, failures
    samples = discover_samples(Path(data_root))
    if not samples:
        raise SystemExit(f"No samples found under {data_root}. Expected a CAD render, a mask, "
                         "a part json and at least one real photo in a folder.")
    return run(samples, out_root, cfg, **kw)
