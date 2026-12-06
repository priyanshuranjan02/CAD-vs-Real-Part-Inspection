"""JSON / CSV / HTML reports."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Dict, List

from .detector import ABSENT, NOT_VISIBLE, PRESENT, InspectionResult

FIELDS = ["stencil_value", "name", "status", "presence_score", "edge_support", "edge_ratio",
          "peer_distance", "n_peers", "dx_px", "dy_px", "rot_deg", "cad_visible_pixels",
          "cad_raw_pixels", "reason",
          # uncertainty metadata (appended; the columns above are unchanged)
          "contour_coverage", "outline_support", "evidence", "needs_review", "review_reasons",
          "sector_ratios"]


def write_json(res: InspectionResult, path: Path, meta: Dict) -> Dict:
    data = {
        **meta,
        "summary": res.counts(),
        "present_parts": [p.name for p in res.parts if p.status == PRESENT],
        "absent_parts": [p.name for p in res.parts if p.status == ABSENT],
        "not_visible_parts": [p.name for p in res.parts if p.status == NOT_VISIBLE],
        "review_summary": res.review_counts(),
        "needs_review_parts": [p.name for p in res.parts if p.needs_review],
        "processing": res.info,
        "parts": [p.to_dict() for p in res.parts],
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def write_csv(res: InspectionResult, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for p in res.parts:
            row = p.to_dict()
            row["review_reasons"] = " | ".join(row["review_reasons"])
            row["sector_ratios"] = json.dumps(row["sector_ratios"], separators=(",", ":"))
            w.writerow(row)


_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1d1f23}
header{background:#1e2228;color:#fff;padding:22px 32px}header h1{margin:0;font-size:24px}
header p{margin:6px 0 0;color:#c4c9d0}
main{padding:24px 32px;max-width:1500px;margin:auto}
section{background:#fff;border-radius:10px;padding:20px 24px;margin-bottom:28px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
h2{margin:0 0 4px;font-size:20px}h3{font-size:16px;margin:22px 0 8px}
.meta{color:#666;font-size:13px;margin-bottom:12px}
.pill{display:inline-block;padding:3px 10px;border-radius:12px;font-size:13px;font-weight:600;margin-right:6px;color:#fff}
.PRESENT{background:#2ecc40}.ABSENT{background:#e62828}.NOT_VISIBLE{background:#969696}
.review{display:inline-block;padding:1px 7px;border-radius:10px;font-size:12px;font-weight:600;background:#fff3cd;color:#7a5b00;border:1px solid #e6c55a}
.ev{color:#555;font-size:12px}
img.fig{width:100%;border-radius:6px;border:1px solid #ddd;margin:6px 0}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:6px 8px;border-bottom:1px solid #eee;text-align:left;vertical-align:middle}
th{background:#fafafa;position:sticky;top:0}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.gallery{display:flex;flex-wrap:wrap;gap:12px}
.card{border:1px solid #e3e3e3;border-radius:8px;padding:8px;width:460px;background:#fcfcfc}
.card img{width:100%}.card .t{font-size:13px;margin-top:4px}
details summary{cursor:pointer;color:#345;font-weight:600}
"""


def _fmt(v, nd=2):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return html.escape(str(v))


def _evidence_cell(p) -> str:
    if p.status == NOT_VISIBLE:
        return ""
    cell = f"<span class=ev>{html.escape(p.evidence.replace('_', ' '))}</span>"
    if p.needs_review:
        why = html.escape("; ".join(p.review_reasons))
        cell = f"<span class=review title=\"{why}\">review</span> " + cell + f"<div class=ev>{why}</div>"
    return cell


def _percent(v) -> str:
    return "" if v is None else f"{100 * v:.1f}%"


def _sectors(v) -> str:
    if v is None:
        return ""
    return html.escape(json.dumps(v, separators=(",", ":")))


def write_html(entries: List[Dict], path: Path, title: str = "CAD vs Real - Part Presence Inspection") -> None:
    """entries: one dict per inspected real image with keys
    sample, real_name, rel_dir (relative to html), files, result (InspectionResult)."""
    out = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
           f"<style>{_CSS}</style></head><body><header><h1>{html.escape(title)}</h1>"
           "<p>Problem Statement 1 - is every part listed in the json present in the real photo?</p></header><main>"]
    # overall summary table
    out.append("<section><h2>Summary</h2><table><tr><th>Sample</th><th>Real image</th>"
               "<th>Present</th><th>Absent</th><th>Not visible in CAD view</th><th>Absent parts</th>"
               "<th>Decisions to review</th></tr>")
    for e in entries:
        c = e["result"].counts()
        absent = ", ".join(html.escape(p.name) for p in e["result"].parts if p.status == ABSENT) or "-"
        out.append(f"<tr><td>{html.escape(e['sample'])}</td><td><a href='#{e['anchor']}'>{html.escape(e['real_name'])}</a></td>"
                   f"<td class=num>{c[PRESENT]}</td><td class=num>{c[ABSENT]}</td><td class=num>{c[NOT_VISIBLE]}</td><td>{absent}</td>"
                   f"<td class=num>{sum(e['result'].review_counts().values())}</td></tr>")
    out.append("</table></section>")

    for e in entries:
        res: InspectionResult = e["result"]
        c = res.counts()
        rd = e["rel_dir"]
        out.append(f"<section id='{e['anchor']}'><h2>{html.escape(e['sample'])} / {html.escape(e['real_name'])}</h2>")
        out.append(f"<div class=meta>Global alignment: {html.escape(json.dumps(res.info.get('global_alignment', {})))}"
                   f" &nbsp;|&nbsp; edge reference: {res.info.get('edge_reference')}</div>")
        out.append(f"<span class='pill PRESENT'>Present {c[PRESENT]}</span><span class='pill ABSENT'>Absent {c[ABSENT]}</span>"
                   f"<span class='pill NOT_VISIBLE'>Not visible {c[NOT_VISIBLE]}</span>"
                   f"<span class=review>{sum(res.review_counts().values())} decision(s) flagged for review</span>")
        out.append(f"<h3>1. Parts present - CAD vs real</h3><img class=fig src='{rd}/{e['files']['1_present']}'>")
        out.append(f"<h3>2. Parts absent in the real image</h3><img class=fig src='{rd}/{e['files']['2_absent']}'>")
        out.append(f"<h3>Overview</h3><img class=fig src='{rd}/{e['files']['3_overview']}'>")
        out.append("<h3>Per-part results</h3><table><tr><th>#</th><th>Part</th><th>Status</th><th>Presence score</th>"
                   "<th>Edge ratio</th><th>Sibling distance</th><th>Offset dx, dy (px)</th><th>CAD px</th><th>Reason</th>"
                   "<th>Evidence</th><th>Contour coverage</th><th>Outline support</th><th>Sector ratios</th></tr>")
        order = sorted(res.parts, key=lambda p: ({ABSENT: 0, PRESENT: 1, NOT_VISIBLE: 2}[p.status], p.stencil_value))
        for p in order:
            off = f"{p.dx_px:+.0f}, {p.dy_px:+.0f}" if p.dx_px is not None else ""
            out.append(f"<tr><td class=num>{p.stencil_value}</td><td>{html.escape(p.name)}</td>"
                       f"<td><span class='pill {p.status}'>{p.status.replace('_', ' ')}</span></td>"
                       f"<td class=num>{_fmt(p.presence_score)}</td><td class=num>{_fmt(p.edge_ratio)}</td>"
                       f"<td class=num>{_fmt(p.peer_distance)}</td><td class=num>{off}</td>"
                       f"<td class=num>{p.cad_visible_pixels}</td><td>{html.escape(p.reason)}</td>"
                       f"<td>{_evidence_cell(p)}</td><td class=num>{_percent(p.contour_coverage)}</td>"
                       f"<td class=num>{_percent(p.outline_support)}</td><td><code>{_sectors(p.sector_ratios)}</code></td></tr>")
        out.append("</table>")
        out.append("<details><summary>Part close-ups (CAD left, real right)</summary><div class=gallery>")
        for p in order:
            if p.status == NOT_VISIBLE:
                continue
            crop = Path(path.parent / rd / "crops" / f"part_{p.stencil_value:03d}.jpg")
            if crop.exists():
                out.append(f"<div class=card><img src='{rd}/crops/{crop.name}'><div class=t>"
                           f"<span class='pill {p.status}'>{p.status}</span> #{p.stencil_value} {html.escape(p.name)}</div></div>")
        out.append("</div></details></section>")
    out.append("</main></body></html>")
    path.write_text("\n".join(out), encoding="utf-8")
