#!/usr/bin/env python3
"""Evaluate detections against hand-labelled ground truth.

    python evaluate.py --data data/AI_sample_CAD --gt ground_truth/sample_ground_truth.json

Only parts that are visible in the CAD view are scored (NOT_VISIBLE parts
cannot be checked from a single photo). "Positive" = part ABSENT, because
catching a missing part is the goal of the inspection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cadinspect.config_schema import ConfigError  # noqa: E402
from cadinspect.detector import ABSENT, NOT_VISIBLE, inspect, resolve_config  # noqa: E402
from cadinspect.parts import extract_regions  # noqa: E402
from cadinspect.io_utils import discover_samples, read_color, read_label_mask, read_part_map  # noqa: E402


def main(argv=None, inspect_fn=inspect) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/AI_sample_CAD"))
    ap.add_argument("--gt", type=Path, default=Path("ground_truth/sample_ground_truth.json"))
    ap.add_argument("--config", type=Path, default=None,
                    help="JSON config (default: config/default.json). A given file must exist and be valid.")
    ap.add_argument("--out", type=Path, default=Path("results/evaluation.md"))
    a = ap.parse_args(argv)
    try:
        cfg = resolve_config(a.config)
    except ConfigError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    gt = {k: v for k, v in json.loads(a.gt.read_text()).items() if not k.startswith("_")}

    tp = fp = fn = tn = 0
    lines = ["# Evaluation on the sample data", "",
             "| Real image | Scenario | Visible parts | Expected absent | Detected absent | Correct |",
             "|---|---|---:|---|---|:---:|"]
    errors = []
    for s in discover_samples(a.data):
        cad = read_color(s.cad_path); labels = read_label_mask(s.mask_path)
        pm = read_part_map(s.json_path, s.mask_path.name)
        regions = extract_regions(labels, pm, cfg.min_area_frac)      # shared by all photos of this CAD
        for rp in s.real_paths:
            key = f"{s.name}/{rp.name}"
            if key not in gt:
                print(f"skip (no ground truth): {key}")
                continue
            res = inspect_fn(read_color(rp), cad, labels, pm, cfg, regions=regions)
            exp_abs = set(gt[key]["absent"])
            vis = [p for p in res.parts if p.status != NOT_VISIBLE]
            det_abs = {p.name for p in vis if p.status == ABSENT}
            for p in vis:
                e, d = p.name in exp_abs, p.status == ABSENT
                tp += e and d; fn += e and not d; fp += d and not e; tn += (not e) and (not d)
                if e != d:
                    errors.append(f"{key}: {p.name} expected {'ABSENT' if e else 'PRESENT'}, got {p.status}")
            ok = "yes" if det_abs == exp_abs else "**no**"
            lines.append(f"| {key} | {gt[key].get('description', '')} | {len(vis)} | "
                         f"{', '.join(sorted(exp_abs)) or '-'} | {', '.join(sorted(det_abs)) or '-'} | {ok} |")
            print(f"{key:40s} expected={sorted(exp_abs)} detected={sorted(det_abs)} -> {ok}")
    n = tp + tn + fp + fn
    acc = (tp + tn) / n if n else 0
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    lines += ["", f"Part-level decisions: **{n}** (visible parts x images)", "",
              "| | Predicted ABSENT | Predicted PRESENT |", "|---|---:|---:|",
              f"| **Actually ABSENT** | {tp} | {fn} |", f"| **Actually PRESENT** | {fp} | {tn} |", "",
              f"Accuracy **{acc:.1%}**, absent-part precision **{prec:.1%}**, absent-part recall **{rec:.1%}**"]
    if errors:
        lines += ["", "Errors:"] + [f"- {e}" for e in errors]
    lines += ["", "_Note: thresholds were set while developing on these same images, so this "
              "shows the method works on the provided cases; it is not an unbiased estimate of "
              "accuracy on new parts (see README - Limitations)._"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\naccuracy={acc:.3f} precision={prec:.3f} recall={rec:.3f}  (TP={tp} FN={fn} FP={fp} TN={tn})")
    print(f"written: {a.out}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
