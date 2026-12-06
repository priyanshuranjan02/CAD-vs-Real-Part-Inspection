#!/usr/bin/env python3
"""CAD vs Real part-presence inspection (VizExperts assignment - Problem Statement 1).

Examples
--------
Inspect every sample found under a data folder (recursive):
    python inspect_parts.py --data data/AI_sample_CAD --out results

Inspect one explicit set of files:
    python inspect_parts.py --real part_Real.jpeg --cad part_CAD.png \
        --mask part_Mask.png --json part_PartNamesToPixelMap.json --out results

Add --show to open the result figures in a window after processing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cadinspect.config_schema import ConfigError  # noqa: E402
from cadinspect.detector import resolve_config  # noqa: E402
from cadinspect.io_utils import Sample, discover_samples  # noqa: E402
from cadinspect.pipeline import run  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="folder with sample(s); searched recursively")
    ap.add_argument("--real", type=Path, nargs="+", help="real photo(s) of the physical part")
    ap.add_argument("--cad", type=Path, help="CAD render image")
    ap.add_argument("--mask", type=Path, help="stencil mask image generated from the CAD model")
    ap.add_argument("--json", type=Path, help="json with part names -> stencil pixel values")
    ap.add_argument("--out", type=Path, default=Path("results"), help="output folder (default: results)")
    ap.add_argument("--config", type=Path, default=None,
                    help="JSON config (default: config/default.json). A given file must exist and be valid.")
    ap.add_argument("--no-html", action="store_true", help="skip the HTML report")
    ap.add_argument("--show", action="store_true", help="display result figures in a window")
    a = ap.parse_args(argv)

    try:
        cfg = resolve_config(a.config)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if a.data:
        samples = discover_samples(a.data)
        if not samples:
            ap.error(f"no samples found under {a.data}")
    elif a.real and a.cad and a.mask and a.json:
        samples = [Sample(a.cad.stem, a.cad, a.mask, a.json, list(a.real))]
    else:
        ap.error("give either --data, or all of --real --cad --mask --json")

    failures = []
    entries = run(samples, a.out, cfg, html=not a.no_html, failures=failures)
    print(f"\nResults written to: {a.out.resolve()}")
    if entries and not a.no_html:
        print(f"Open the report:    {(a.out / 'index.html').resolve()}")
    if failures:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "skipped_inputs.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
        print(f"\n{len(failures)} input(s) could not be processed (details above and in "
              f"{(a.out / 'skipped_inputs.json').resolve()}); exit code 2.", file=sys.stderr)

    if a.show:
        import cv2
        for e in entries:
            for key in ("1_present", "2_absent"):
                img = cv2.imread(str(e["out_dir"] / e["files"][key]))
                h, w = img.shape[:2]
                k = min(1.0, 1600 / w)
                cv2.imshow(f"{e['real_name']} - {key}", cv2.resize(img, None, fx=k, fy=k))
            print("Press any key in the image window to continue...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
