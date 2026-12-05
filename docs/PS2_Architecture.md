# Problem Statement 2: Architecture for location and dimension verification

**Question.** Beyond *"is the part there?"*, is each present part **at the correct location** and **of the correct dimensions** compared with the CAD?

Answering this needs something PS1 does not: **metric** measurements (millimetres and degrees), compared against **tolerances**, with a known **measurement uncertainty**. The architecture below adds those pieces around the PS1 presence module.

![PS2 architecture](diagrams/ps2_architecture.png)

<div style="page-break-before: always"></div>

## A. Offline: the per-product "inspection recipe" (built once from CAD)

| Component | What it does | Why |
|---|---|---|
| **CAD ingestion** | Read the STEP / mesh assembly: part tree, each part's nominal 6-DoF pose in the assembly frame, geometry. | Single source of truth for "where each part should be". |
| **Tolerances** | PMI / GD&T from the CAD if present, otherwise a per-part tolerance table (for example "bolt centre ±1.0 mm, washer Ø 30 ±0.5 mm"). | A deviation only means something relative to a tolerance. |
| **Feature extractor** | For each part, compute the features to measure: datum frame, hole and bolt centres, circle diameters, edge lines, lengths between features. | We measure *features* (a hole centre, an edge), not whole images. Features can be fitted with sub-pixel accuracy. |
| **Inspection views** | Choose camera poses (or a camera rig) so that every critical feature is seen well, ideally square-on. Render per-part stencil masks, depth and edge maps, as provided for PS1. | Hidden parts, like the many `NOT_VISIBLE` ones in the sample, need another view. |
| **Synthetic data generator** | Domain-randomised renders of the CAD (materials, lights, backgrounds, small pose noise, missing or shifted parts). Used to train part segmentation, key-point and pose models with few or no real labels. | Labelled real defects are rare. CAD gives unlimited labelled data. |
| **Recipe** | Versioned bundle: parts, features, tolerances, views, models, thresholds. | Reproducible, auditable, one per product revision. |

## B. Online: every inspected assembly

1. **Acquisition.** A calibrated camera (intrinsics and lens distortion) on a fixture. Ideally there are fiducial markers (ArUco / ChArUco) on the fixture to fix scale and pose. Optionally a depth sensor, stereo pair or structured light, needed when parts sit at different depths or when out-of-plane errors matter.

2. **Global 6-DoF registration** (camera ↔ assembly). One of three routes:
   * a known fixture plus markers gives a direct pose (most robust on a production line);
   * otherwise, 2D–3D correspondences between the photo and CAD renders (an edge or learned feature matcher, which must cope with the render/photo domain gap, as PS1 showed) followed by PnP + RANSAC;
   * then **render-and-compare refinement** on silhouettes and edges. This is PS1's global alignment step, extended from 2D shift/zoom to full 6-DoF.

   The output is the camera pose *and its uncertainty*.

3. **Render CAD at the measured pose.** This gives expected per-part masks, depth, edges and the projected location of every feature. In PS1 this render was provided; here it is produced on demand.

4. **Presence check (PS1 module, unchanged).** PRESENT / ABSENT / NOT VISIBLE. Only present parts go on to measurement; absent parts go straight to the decision step as `MISSING`.

5. **Per-part measurement.**
   * *2D route:* refine the part pose locally. This is PS1's oriented-edge search, extended with scale and continuous optimisation. Then fit the part's features with sub-pixel precision: ellipse fitting for circular washers and holes (a circle seen in perspective is an ellipse), line fitting for edges, hexagon fitting for bolt heads. A segmentation model prompted by the projected CAD mask (for example SAM) can supply a clean silhouette first.
   * *3D route (with depth):* crop the point cloud with the projected mask and run ICP against the part's CAD mesh. This gives a 6-DoF part pose plus a per-point signed distance (a surface-deviation heat-map).

6. **Metric conversion.** Pixel measurements become millimetres in the assembly frame. A feature on a known CAD face (a bolt on the front plate) is back-projected: the camera ray meets that face's plane, whose pose is known from step 2. With depth, 3D points are used directly. The pixel footprint at each feature (mm/px) feeds the uncertainty budget.

7. **Deviation analysis** for each part and feature:
   * **Location:** Δx, Δy, Δz (mm) of the feature centre, and Δθ of the part orientation, relative to the nominal pose from the CAD.
   * **Dimensions:** measured minus nominal for diameters, lengths and spacings (for example washer Ø, bolt pitch circle, plate width).
   * **Uncertainty:** combine pose uncertainty, fitting residuals and calibration error (for example ± k·σ) so every measurement has an error bar.

8. **Decision per part:** `OK` / `OUT OF TOLERANCE` / `MISSING` / `INCONCLUSIVE`. The result is `INCONCLUSIVE` when the uncertainty interval crosses the tolerance limit, or when the feature is not visible; the system then asks for another view or a human check instead of guessing.

## C. Outputs and feedback

* **Operator view:** CAD/real overlays (as in PS1), deviation arrows scaled by tolerance, heat-maps, and a part list sorted by severity.
* **Report:** a JSON record per assembly, plus images, sent to MES / QMS for traceability. SPC charts per part and feature show drift (for example a fixture slowly shifting) before parts go out of tolerance.
* **Human review loop:** operator confirmations and overrides become labelled data. They are used to recalibrate thresholds and retrain models, and they produce a new recipe version.

---

## How the PS1 prototype maps onto this architecture

| Architecture stage | PS1 prototype today |
|---|---|
| 2. Global registration | 2D shift + zoom refinement from all part outlines (`align.py`) |
| 3. Render at pose | Uses the provided render and mask (fixed viewpoint) |
| 4. Presence | Fully implemented (`detector.py`) |
| 5. Per-part measurement | Coarse: best-fit shift and rotation per part (`dx_px`, `dy_px`, `rot_deg` in `report.json`) |
| 6–8 | Not implemented: needs camera calibration, scale and tolerances |

**What the prototype already shows, and why the full architecture is needed.** In `BG_00_TestImage2` the top-right bolt and washer were moved and rotated. Comparing each washer's fitted offset in that photo with the reference photo `BG_00`:

* untouched washers change by 6–13 px, which is registration and fitting noise;
* the moved washer changes by about 22 px.

So a location signal exists, but it is too close to the noise floor for a reliable accept/reject decision. The bolt-head offsets are noisier still (±40 px, with rotations hitting the ±30° search limit). That happens because (a) the hexagon repeats every 60°, (b) only the outline is used, without sub-pixel feature fitting, and (c) there is no calibration, so pixels cannot be turned into millimetres. These are exactly what stages 2, 5 and 6 above address.

## Technology choices (indicative)

| Concern | Option |
|---|---|
| Calibration / markers | OpenCV `calibrateCamera`, ChArUco boards on the fixture |
| CAD handling and rendering | OpenCascade / `pythonocc` for STEP and PMI; `pyrender` / Blender (BlenderProc) for rendering and synthetic data |
| Pose estimation | Fixture + markers → PnP; model-based: render-and-compare refiners (MegaPose / FoundationPose-style), LINE-MOD templates |
| Segmentation / key points | Mask R-CNN / YOLO-seg trained on synthetic data, or SAM prompted by the projected CAD mask |
| 3D | Open3D (ICP, signed distances) with a structured-light or stereo sensor |
| Measurement | Sub-pixel edges (Canny + Devernay), RANSAC ellipse / line fits |
| Serving | Containerised inference service (GPU), a recipe store, a results database, and a web dashboard |

## Key risks and mitigations

* **Render/photo domain gap.** Match on geometry (edges, silhouettes, key points), not appearance. Train on domain-randomised synthetic data.
* **Reflective metal hardware (bolts, washers).** Use diffuse or polarised lighting, cross-polarisation filters, and HDR capture.
* **Occlusion / single view.** Plan inspection views offline. Report `INCONCLUSIVE` rather than guessing.
* **Accuracy claims.** Run a Gauge R&R study on known-good and deliberately offset assemblies before the system makes accept/reject decisions.
