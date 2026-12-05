"""Builds ps2_architecture.dot with fixed coordinates (inches) and renders it with neato -n2."""
import subprocess
P = 72  # points per inch
nodes, edges = [], []
def node(name, x, y, label, w=3.1, h=0.95, fill="#ffffff", color="#5b6470", shape="box", style="rounded,filled", fs=11, extra=""):
    nodes.append(f'{name} [pos="{x*P},{y*P}!", width={w}, height={h}, fixedsize=true, shape={shape}, style="{style}", '
                 f'fillcolor="{fill}", color="{color}", fontsize={fs}, label="{label}" {extra}];')
def panel(name, x, y, w, h, fill, color, title, tcolor):
    nodes.append(f'{name} [pos="{x*P},{y*P}!", width={w}, height={h}, fixedsize=true, shape=box, style="rounded,filled", '
                 f'fillcolor="{fill}", color="{color}", label=""];')
    tw = sum(0.118 if c.isupper() else 0.085 for c in title)  # approx. text width (in) at 13 pt
    nodes.append(f'{name}_t [pos="{(x-w/2+0.2+tw/2)*P},{(y+h/2-0.22)*P}!", shape=plaintext, label="{title}", fontsize=13, '
                 f'fontcolor="{tcolor}", labeljust=l, width=0, height=0, margin=0, style="", fillcolor=none];')
def pt(name, x, y):
    nodes.append(f'{name} [pos="{x*P},{y*P}!", shape=point, width=0.01, height=0.01, color="#888888"];')
def edge(a, b, **kw):
    attrs = ", ".join(f'{k}="{v}"' for k, v in kw.items())
    edges.append(f"{a} -> {b} [{attrs}];")

panel("pA", 7.2, 9.15, 14.0, 2.6, "#eaf2fb", "#9dbbe0", 'A. OFFLINE - per product \\"inspection recipe\\", built once from the CAD model', "#1f4e79")
panel("pB", 7.2, 5.0, 14.0, 3.6, "#edf7ef", "#9fcfaa", "B. ONLINE - every inspected assembly", "#1e6b34")
panel("pC", 5.5, 1.85, 10.6, 1.75, "#f5edf9", "#c9a6db", "C. OUTPUTS and FEEDBACK", "#6b2f84")
# offline
node("cad", 1.8, 9.5, "CAD assembly\\n(STEP / mesh, part tree,\\nnominal poses)", fill="#d6e6f7")
node("tol", 1.8, 8.4, "Tolerances\\n(PMI / GD&T or a\\nper-part tolerance table)", fill="#d6e6f7")
node("views", 5.5, 9.5, "Inspection views\\ncamera poses that see every\\ncritical part; render masks,\\ndepth, edges (as in PS1)", h=1.0)
node("feat", 5.5, 8.4, "Feature extractor\\nper part: datum frame, hole /\\nbolt centres, edges, circles,\\nnominal dimensions", h=1.0)
node("synth", 9.2, 9.5, "Synthetic data generator\\ndomain-randomised renders ->\\ntrain part segmentation,\\nkey-point and pose models", h=1.0)
node("recipe", 12.5, 8.6, "Inspection recipe\\nparts, features, tolerances,\\nviews, models, thresholds", w=2.9, h=1.0, fill="#fff4d6", color="#c9a227", shape="folder", style="filled")
for a, b in [("cad", "views"), ("cad", "feat"), ("tol", "feat"), ("views", "synth"), ("synth", "recipe"), ("feat", "recipe")]:
    edge(a, b)
# online - snake: row 1 left->right, row 2 right->left
y1, y2 = 5.75, 4.0
node("cap", 1.8, y1, "1. Acquisition\\ncalibrated camera(s) on a fixture,\\nfiducial markers; optional depth /\\nstereo / structured light", fill="#d7efdc", h=1.0)
node("glob", 5.5, y1, "2. Global 6-DoF registration\\nfixture pose / markers, or feature\\nmatching + PnP-RANSAC, refined\\nby render-and-compare", h=1.0)
node("rend", 9.2, y1, "3. Render CAD at measured pose\\nexpected per-part masks, depth,\\nedges and feature locations", h=1.0)
node("pres", 12.6, y1, "4. Presence check\\n(PS1 module)\\npresent / absent / not visible", w=2.9, h=1.0)
node("loc", 12.6, y2, "5. Per-part measurement\\nlocal pose refinement (2D edges\\nor 3D ICP); sub-pixel circle /\\nline fitting of key features", w=2.9, h=1.05)
node("metric", 9.2, y2, "6. Metric conversion\\nray-plane intersection with the\\nknown mounting face, or depth:\\npixels -> mm, with uncertainty", h=1.05)
node("dev", 5.5, y2, "7. Deviation analysis\\nposition error (mm), rotation (deg),\\ndimension error vs nominal,\\nuncertainty budget", h=1.05)
node("dec", 1.8, y2, "8. Decision per part\\nOK | OUT OF TOLERANCE |\\nMISSING | INCONCLUSIVE", fill="#fde2e2", color="#c0392b", h=1.05)
for a, b in [("cap", "glob"), ("glob", "rend"), ("rend", "pres"), ("pres", "loc"), ("loc", "metric"), ("metric", "dev"), ("dev", "dec")]:
    edge(a, b, penwidth=1.4)
# recipe feeds
dash = dict(style="dashed", color="#c9a227", fontcolor="#8a6d00", fontsize=9)
edge("recipe", "glob", label="models, views", **dash)
edge("recipe", "rend", **dash)
pt("w1", 14.55, 8.6); pt("w2", 14.55, 4.88); pt("w3", 7.4, 4.88)
edge("recipe", "w1", arrowhead="none", **dash)
edge("w1", "w2", arrowhead="none", label="nominal dims + tolerances", **dash)
edge("w2", "w3", arrowhead="none", **dash)
edge("w3", "dev", **dash)
# outputs
node("hmi", 5.5, 1.65, "Operator view\\noverlays, deviation arrows,\\nheat-maps, part list", h=0.9)
node("mes", 1.8, 1.65, "Report to MES / QMS\\nJSON + images, traceability,\\nSPC trends per part", h=0.9)
node("fb", 9.2, 1.65, "Human review and re-training\\nconfirm / override, new data,\\nthreshold re-calibration", h=0.9)
edge("dec", "hmi"); edge("dec", "mes"); edge("hmi", "fb")
fbs = dict(style="dashed", color="#8e44ad", fontcolor="#8e44ad", fontsize=9)
pt("f1", 15.1, 1.65); pt("f2", 15.1, 9.3)
edge("fb", "f1", arrowhead="none", **fbs)
edge("f1", "f2", arrowhead="none", label="improve recipe", **fbs)
edge("f2", "recipe", **fbs)

dot = ['digraph PS2 {', 'graph [splines=line, bgcolor="white", pad=0.25, outputorder=nodesfirst, fontname="DejaVu Sans"];',
       'node [fontname="DejaVu Sans", penwidth=1.2]; edge [color="#5b6470", fontname="DejaVu Sans", arrowsize=0.7];']
dot += nodes + edges + ["}"]
open("ps2_architecture.dot", "w").write("\n".join(dot))
for fmt in ("png", "svg"):
    extra = ["-Gdpi=150"] if fmt == "png" else []
    subprocess.run(["neato", "-n2", f"-T{fmt}", *extra, "ps2_architecture.dot", "-o", f"ps2_architecture.{fmt}"], check=True)
