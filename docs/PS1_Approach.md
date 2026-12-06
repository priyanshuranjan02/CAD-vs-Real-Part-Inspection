# Problem Statement 1: Part presence detection (working code)

**Goal.** For each part listed in the json, decide whether it is **present** or **absent** in the real photo. Highlight the present parts in the CAD and real images, and the absent parts in the real image.

![PS1 pipeline](diagrams/ps1_pipeline.png)

## 1. Understanding the data

| File in sample | Role |
|---|---|
| `BG_00.png`, `BG_00_TestImage*.png` | Real photos. `BG_00` shows the full assembly; the test images have parts removed or moved. |
| `FG_00.png` | CAD render from (about) the same viewpoint as the photo |
| `Mask_00_00.bmp` | Stencil mask. Each pixel holds the stencil value of the CAD part seen there (stored in the red channel of a 24-bit BMP). |
| `0000.json` | Part name → stencil value |

The brief names the files `<>_Real.jpeg`, `<>_CAD.png`, `<>_Mask.png`, `<>_PartNamesToPixelMap.json`. The loader accepts both naming styles. It also accepts several real photos per CAD reference, and it reads three json layouts.

Things noticed while looking at the data, and how the code handles each:

1. **The CAD render and the photo look very different.** The render is blue/black with synthetic textures; the photo is grey paint and silver hardware on a patterned bedsheet. Pixel, colour or texture comparison between the two does not transfer. I tested it: gradient-texture correlation between render and photo was near zero, even for parts that are present. Geometry does transfer, so the main cue is built on part **outlines**.
2. **The mask has "seam" pixels.** Thin 1–2 px lines of unrelated stencil values run along part borders. For example, `M10_nuts_*` have 72–291 px scattered over the whole object. These are removed with a 3×3 morphological opening and a minimum connected-component area, so they don't count as visible parts.
3. **Many json parts are not visible in this view.** Nuts on the back of bolts, hidden washers and so on. A single photo cannot confirm or deny these, so they are reported as **NOT VISIBLE (cannot be verified)** instead of being guessed.
4. **The photo is only approximately registered to the render.** The offset is about 10–40 px at 4032 px width, and the bolt heads are turned at arbitrary angles. Every match therefore searches a small window of shift and rotation.

## 2. Method

### Step 1: Part regions from the stencil mask
For every json entry the code builds a binary mask, cleans it (opening + area filter, with minimum area = 2×10⁻⁵ of the image) and records its visible pixel count. A part with no surviving pixels is `NOT_VISIBLE`.

### Step 2: Global alignment refinement
The outlines of *all* visible parts are matched together against the photo's edges, over shifts of ±4 % and zooms of 0.97–1.03. The correction is applied only if it improves the match. This removes the global offset between render and photo.

### Step 3: Geometric cue (contour edge support, LINE-MOD style)
* **Photo:** a colour gradient is computed (per pixel, the strongest Lab channel). It is normalised by the 97th percentile inside the object, so the method doesn't depend on exposure.
* **Response maps:** 16 orientation-specific maps, `strength · |cos(θ − θ_bin)|^8`, which accept edges within about ±25° of the expected direction. Polarity is ignored, because a part can be lighter or darker than what lies behind it.
* **Template:** the oriented boundary points of the part's CAD mask.
* **Search:** the template is shifted by ±0.25 × part diameter and rotated by −30…+30° (a hexagon repeats every 60°). The best mean response is the part's **edge support**.
* **Normalisation:** edge support is divided by a per-image reference, the 75th percentile over all small parts. The resulting **edge ratio** is lighting-independent and still works when up to about 70 % of parts are missing.

A missing part leaves either no edges where its outline should be (a plain or painted surface) or edges of a different shape (an empty hole is a smaller circle, not a hexagon). Both give a low edge ratio.

### Step 4: Photometric cue (consistency with sibling parts)
Clutter can fool the edge cue. In `TestImage3` the bolt head is removed and the spot is covered with scribbles, so there are edges everywhere. To catch this, every instance of the same **part type** (instance numbers stripped: `large_washer_3` → `large_washer`, `Bolts_M8_2` → `bolts_m8`) is compared with its siblings of similar size that passed Step 3. The comparison uses Lab colour histograms inside the fitted outline, and the score is the distance to the **closest** sibling. A real part closely resembles at least one other instance, even when lighting varies across the assembly.

### Step 5: Decision
```
PRESENT      edge_ratio >= 0.62  AND  (sibling_distance <= 0.47  OR  fewer than 2 siblings)
ABSENT       otherwise
NOT_VISIBLE  part not in the CAD mask (or only seam pixels)
presence_score = sigmoid((edge_ratio-0.62)/0.06) * sigmoid((0.47-sibling_distance)/0.05)
```
Each part also gets a plain-English `reason`, for example *"weak edge support along CAD outline (0.10 of reference)"* or *"appearance differs from sibling parts (distance 0.55)"*.

All thresholds are in `config/default.json`.

### Stage 6: occlusion and uncertainty reporting

The classification above remains `PRESENT`, `ABSENT` or `NOT_VISIBLE`. A later pass adds separate evidence metadata; it does not promote an uncertain decision to another status or change the detector's decision. `presence_score` remains a heuristic detection score, not a calibrated probability.

The evidence categories describe the cues available for each decision:

| Evidence | Meaning | Review |
|---|---|---|
| `strong_presence` | Edge and available sibling cues clear their decision margins. | No |
| `presence_edges_only` | Outline edges pass; there are not enough usable siblings for the appearance comparison. The decision rests on one cue. | Yes |
| `marginal_presence` | Edge or sibling evidence lies within the configured softness margin. | Yes |
| `strong_absence` | Outline edge support is clearly below threshold and few outline sectors match. | No |
| `marginal_absence` | Edge support is below, but near, its threshold. | Yes |
| `possible_occlusion` | The whole outline fails while at least the configured fraction of angular sectors still has edge support. Coverage or damage is another possible explanation. | Yes |
| `conflicting_cues` | Outline edges pass, but sibling appearance disagrees. | Yes |
| `insufficient_coverage` | Too little of the fitted outline is inside the image frame. | Yes |
| `insufficient_evidence` | The outline is too short or lacks enough sector information to localise support. | Yes |
| `not_visible` | The CAD mask does not expose the part in this view. | No; it cannot be decided from this view. |

Review margins are multiples of the existing edge and peer sigmoid softness settings. `review_min_coverage` flags a fitted outline that falls below the configured in-frame fraction. The outline is also divided into angular sectors; the sector count adapts to the number of contour samples, empty sectors remain empty, and each sector ratio is capped at 1.5. `occlusion_min_supported_fraction` only identifies a possible occlusion for an `ABSENT` decision when some sectors still match. These are transparent heuristics, not an occlusion segmentation model.

The supplied five-photo set exercises partly covered and cluttered outlines. In deterministic synthetic scenes, a partly covered washer remains `PRESENT` with support in three quarters of its outline sectors; a concentric-ring decoy yields review because edge and sibling cues conflict or because support is localized. A unique part with edge-rich clutter is classified `PRESENT` from edges alone, so Stage 6 flags it for review. A more difficult counterexample is a shifted, photo-realistic part-like decoy: when both its outline and sibling appearance pass, the current cues report `PRESENT` with strong evidence and do not detect that the expected part itself is missing. This is a known false-positive failure case; resolving it needs independent information such as another view or a verifier that can distinguish a real part from a visually matching decoy. Heavy occlusion can also remove all outline evidence and look like a confident absence. The `possible_occlusion` label means “inspect this case,” not that occlusion was identified or solved. A single viewpoint cannot recover evidence that is fully hidden.

The thresholds were evaluated on the supplied five photos, the same set used for the assignment result. They are not independent generalization evidence and should not be treated as production calibration. Review flags are aids for inspection, not accept/reject guarantees.

## 3. Results on the provided data

| Real image | What was changed | Detected absent | Correct |
|---|---|---|:---:|
| `BG_00.png` | nothing (reference) | – | ✅ |
| `BG_00_TestImage.png` | top-right bolt **and** washer removed (painted over) | `large_washer_1`, `hex nut …BRep_1.021` | ✅ |
| `BG_00_TestImage2.png` | top-right bolt + washer moved/rotated (still present) | – | ✅ |
| `BG_00_TestImage3.png` | top-left bolt head removed (scribbled); washer kept | `hex nut …BRep_1.017` (its washer is correctly PRESENT) | ✅ |
| `TestCase2/BG_00.png` | two upper plate bolts missing (empty holes) | `Bolts_M8_2`, `Bolts_M8_1` | ✅ |

There are 64 part-level decisions (visible parts × images): 5 true absent, 59 true present, 0 errors. Separation margins: four of the five missing parts score an edge ratio of 0.10–0.57, against ≥ 0.76 for every present part. The fifth, the scribbled bolt, gets an edge ratio of 0.78 because the scribble has edges. It is caught by the sibling cue instead: distance 0.55, against ≤ 0.38 for every present part. That is exactly why the two cues are combined.

The same thresholds also pass a synthetic test (`tests/`) that was not used for tuning. It has different colours, sensor noise, blur, a 7 px misregistration, randomly rotated bolt heads, and a removed washer+bolt pair plus an empty bolt hole. It runs with 3 random seeds and also at a different photo resolution.

![Present parts, CAD vs real](images/present_BG_00.jpg)
*Reference photo: every visible part found. Outlines on the photo are drawn at each part's fitted pose.*

![Absent part, TestImage3](images/absent_TestImage3.jpg)
*TestImage3: the bolt head is missing (scribbled over). Its washer is still there and stays PRESENT.*

![TestCase2 overview](images/overview_TestCase2.jpg)
*TestCase2: the two upper plate bolts are missing (empty holes). The full part list is on the right.*

**Runtime:** about 8–15 s for a 12 MP image (32 parts) on one CPU core, depending on the machine, mostly the pose search. It could be parallelised per part or moved to the GPU.

## 4. Limitations (honest)

* **Thresholds were tuned on the same 5 images they are evaluated on.** The synthetic test shows the method transfers, but a real accuracy figure needs a held-out labelled set.
* **The viewpoint must roughly match the CAD render**, as in the sample data. For arbitrary viewpoints, the render has to be produced from an estimated camera pose (stage 2–3 of the PS2 architecture).
* **The sibling cue needs at least 2 siblings that pass the edge check.** A unique part that is covered by edge-rich clutter could still be reported present. Adding a third, learned cue (below) would close this gap.
* **Extra parts are not reported.** Parts that exist in the photo but not in the CAD (for example, the extra nut inside the top-left of the box in `BG_00`) are out of scope for this check.

## 5. How this would be scaled up
* **Add a learned verifier per part type.** Train a small CNN or ViT on CAD-rendered crops with domain randomisation (materials, lights, backgrounds) plus a few real crops, outputting P(present). Fuse it with the two cues above.
* **Use a promptable segmenter** such as SAM, prompted with the projected CAD mask, to get the real part silhouette. Then compare it with the CAD silhouette (IoU, Chamfer).
* **Calibrate thresholds per product** on a labelled validation set, with a cost-weighted operating point: missing a part costs more than a false alarm.
