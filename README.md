# CAD vs Real: Part Presence Inspection

**An automated computer-vision system for verifying whether CAD-defined components are present in real-world assembly photographs.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)](https://opencv.org/)
[![Tests](https://img.shields.io/badge/Tests-531%20passed-success)]()
[![Status](https://img.shields.io/badge/PS1-Implemented-brightgreen)]()
[![Status](https://img.shields.io/badge/PS2-Architecture%20Proposed-orange)]()

---

## Overview

**CAD vs Real: Part Presence Inspection** is a computer-vision project developed as part of the VizExperts assignment.

The system compares a CAD assembly render, a stencil mask, a part-name-to-pixel mapping, and real assembly photographs to determine whether each CAD-listed component is present or absent.

Unlike conventional image-comparison approaches, the system focuses primarily on geometric evidence. This helps address the visual differences between synthetic CAD renders and real photographs, including changes in material, lighting, colour, and background.

The project addresses two problem statements:

| Problem statement | Objective | Status |
|---|---|---|
| **PS1 – Part Presence Inspection** | Detect missing and present components and generate visual inspection reports. | Implemented |
| **PS2 – Location and Dimension Verification** | Design an architecture for checking component positions, orientations, and dimensions against CAD tolerances. | Proposed architecture |

## Key Features

- **CAD-guided part extraction:** Decodes stencil masks into individual component regions using the supplied JSON mapping.
- **Global image alignment:** Refines CAD-to-photo alignment to account for small translation and scale differences.
- **Geometric verification:** Uses orientation-aware edge matching and local pose search to evaluate component boundaries.
- **Sibling consistency:** Compares components of the same type to reduce false detections caused by clutter.
- **Visibility-aware decisions:** Reports components hidden in the supplied CAD view as `NOT_VISIBLE` rather than guessing.
- **Uncertainty and occlusion reporting:** Adds evidence categories, sector-level support, coverage information, and human-review flags without changing the detector's classification.
- **Visual inspection reports:** Generates annotated CAD images, real-image overlays, JSON/CSV reports, and an HTML summary.
- **Input and configuration validation:** Handles invalid images, incompatible aspect ratios, missing inputs, and invalid configuration values.
- **Regression and adversarial testing:** Includes synthetic scenarios, frozen regression checks, and report-validation tests.

## System Workflow

![Project overview](docs/images/overview_TestImage.jpg)

*Example inspection result: green indicates present components and red indicates absent components.*

### Visual Results Gallery

The following committed outputs demonstrate how the detector handles complete and incomplete assemblies. Green highlights indicate components classified as present; red highlights indicate components classified as absent.

| Complete assembly | Missing bolt and washer |
|---|---|
| ![Complete assembly inspection](results/AI_sample_CAD/BG_00/3_overview.jpg) | ![Missing bolt and washer inspection](results/AI_sample_CAD/BG_00_TestImage/3_overview.jpg) |
| **All expected visible components detected** | **Missing components highlighted in the inspection output** |

### Additional Missing-Part Scenario

![Two missing upper plate bolts](results/TestCase2/BG_00/3_overview.jpg)

**Two upper plate bolts missing.**

Separate overlays: [Present components](results/AI_sample_CAD/BG_00_TestImage/1_present.jpg) · [Absent components](results/AI_sample_CAD/BG_00_TestImage/2_absent.jpg)

---

### PS1 – Part Presence Inspection

The inspection pipeline follows these steps:

1. **Input processing:** Loads the CAD render, real photographs, stencil mask, and JSON part mapping.
2. **Part-region extraction:** Builds and cleans individual component masks from the stencil.
3. **Visibility assessment:** Identifies components that cannot be verified from the supplied CAD view.
4. **Global registration:** Refines the alignment between CAD geometry and the real photograph.
5. **Geometric analysis:** Matches CAD component outlines against orientation-specific edge responses in the photograph.
6. **Sibling comparison:** Uses appearance consistency between similar components as a second verification cue.
7. **Classification:** Assigns `PRESENT`, `ABSENT`, or `NOT_VISIBLE`.
8. **Evidence assessment:** Adds uncertainty categories, contour-sector support, and review recommendations.
9. **Report generation:** Produces annotated images and structured inspection reports.

### Detection Methodology

The detector combines two principal cues:

| Cue | Purpose |
|---|---|
| Geometric edge support | Checks whether the expected CAD component boundary is supported by edges in the real photograph. |
| Sibling appearance consistency | Compares the component with similar instances to identify potentially misleading edges or clutter. |

The combined evidence is used to classify components.

The Stage 6 assessment adds a separate evidence layer. It does not override the original classification.

### Classification and Evidence Categories

**Primary classification:**

| Status | Meaning |
|---|---|
| `PRESENT` | Sufficient detection evidence supports the component's presence. |
| `ABSENT` | The expected component is not sufficiently supported by the detector. |
| `NOT_VISIBLE` | The component is not observable in the supplied CAD view. |

**Additional evidence categories:**

| Evidence category | Meaning |
|---|---|
| `strong_presence` | Strong geometric and available sibling evidence. |
| `presence_edges_only` | Edge evidence supports presence, but sibling evidence is insufficient. |
| `marginal_presence` | Presence evidence is close to configured decision margins. |
| `strong_absence` | Strong evidence of absence. |
| `marginal_absence` | Absence evidence is close to the configured threshold. |
| `possible_occlusion` | Some outline sectors retain support despite an overall absence decision. |
| `conflicting_cues` | Geometric and sibling evidence disagree. |
| `insufficient_coverage` | Too little of the fitted outline lies inside the image frame. |
| `insufficient_evidence` | Available outline or sector evidence is insufficient. |
| `not_visible` | The component cannot be verified from this view. |

These categories are inspection aids, not calibrated confidence probabilities or guarantees that occlusion has been solved.

## Sample Results

The implementation was evaluated on the five supplied sample photographs.

| Input image | Scenario | Detected absent components |
|---|---|---|
| `BG_00.png` | Complete assembly | None |
| `BG_00_TestImage.png` | Top-right bolt and washer removed | `large_washer_1`, `hex nut ... BRep_1.021` |
| `BG_00_TestImage2.png` | Top-right bolt and washer moved | None |
| `BG_00_TestImage3.png` | Top-left bolt head removed and scribbled over | `hex nut ... BRep_1.017` |
| `TestCase2/BG_00.png` | Two upper plate bolts missing | `Bolts_M8_2`, `Bolts_M8_1` |

**Observed sample results:**
- 64 visible part-level decisions across five photographs.
- 59 present and 5 absent decisions.
- 0 errors on the supplied labelled sample cases.
- Hidden components are reported as `NOT_VISIBLE` and excluded from visible-part decisions.

These results are specific to the supplied sample set. The decision thresholds were tuned on these photographs, so the result should not be interpreted as an independent generalization or production-accuracy estimate.

## Stage 6: Uncertainty and Occlusion Assessment

Stage 6 improves the interpretability of inspection results by adding:

- Edge and sibling evidence assessment.
- Configurable review margins.
- Angular sector-level outline support.
- In-frame contour coverage.
- Possible-occlusion indicators.
- Review recommendations for uncertain or conflicting cases.
- Extended JSON, CSV, HTML, and batch summary reporting.

**Important:** Uncertainty metadata is separate from classification. It does not change `PRESENT`, `ABSENT`, or `NOT_VISIBLE`.

Known limitations include difficult photo-realistic decoys that can resemble the expected component, heavy occlusion that can resemble confident absence, and the inability to recover evidence hidden from a single camera view.

More details: [`docs/PS1_Approach.md`](docs/PS1_Approach.md).

## PS2 – Location and Dimension Verification

PS2 extends the inspection concept beyond part presence.

The proposed architecture describes how a production inspection system could verify:

- Component position and orientation.
- Dimensional deviations in millimetres.
- Feature-level tolerances and GD&T.
- Camera calibration and 6-DoF registration.
- 2D feature fitting and optional 3D point-cloud measurements.
- Measurement uncertainty and tolerance-based decisions.

The proposed output states are `OK`, `OUT OF TOLERANCE`, `MISSING`, and `INCONCLUSIVE`.

**PS2 is a high-level architecture proposal.** Metric measurement, calibrated 3D inspection, and tolerance-based acceptance are not implemented in the current PS1 prototype.

Read the full design: [`docs/PS2_Architecture.md`](docs/PS2_Architecture.md).

## Technology Stack

| Technology | Usage |
|---|---|
| Python | Core implementation |
| OpenCV | Image processing, morphology, gradients, and edge analysis |
| NumPy | Numerical computation and mask operations |
| Pillow | Image handling and rendering |
| Pytest | Automated testing |
| JSON / CSV / HTML | Configuration, inspection reports, and summaries |

The current PS1 implementation runs on CPU and does not require a GPU or deep-learning framework.

## Project Structure

```text
CAD-vs-Real-Part-Inspection/
│
├── config/
│   └── default.json
│
├── docs/
│   ├── PS1_Approach.md
│   ├── PS2_Architecture.md
│   ├── VizExperts_Solution_Report.pdf
│   ├── diagrams/
│   └── images/
│
├── src/
│   └── cadinspect/
│       ├── io_utils.py
│       ├── parts.py
│       ├── edges.py
│       ├── align.py
│       ├── detector.py
│       ├── visualize.py
│       ├── report.py
│       └── pipeline.py
│
├── tests/
│   ├── test_uncertainty.py
│   ├── test_uncertainty_reports.py
│   └── ...
│
├── ground_truth/
├── results/
├── inspect_parts.py
├── evaluate.py
├── requirements.txt
└── README.md
```

## Installation

**Requirements:** Python 3.9 or later.

Clone the repository:

```bash
git clone https://github.com/priyanshuranjan02/CAD-vs-Real-Part-Inspection.git

cd CAD-vs-Real-Part-Inspection
```

Create and activate a virtual environment:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Dataset Setup

The sample dataset is not included in the repository. Obtain the dataset from the assignment materials and place it under:

```text
data/
└── AI_sample_CAD/
    ├── BG_00.png
    ├── FG_00.png
    ├── Mask_00_00.bmp
    ├── 0000.json
    └── ...
```

The loader supports both the assignment's naming convention and the supplied sample-data naming convention.

## Running the Project

### 1. Inspect a dataset

```bash
python inspect_parts.py \
  --data data/AI_sample_CAD \
  --out results
```

### 2. Inspect explicit input files

```bash
python inspect_parts.py \
  --real part_Real.jpeg \
  --cad part_CAD.png \
  --mask part_Mask.png \
  --json part_PartNamesToPixelMap.json \
  --out results
```

### 3. Display result figures

```bash
python inspect_parts.py \
  --data data/AI_sample_CAD \
  --out results \
  --show
```

### 4. Evaluate against ground truth

```bash
python evaluate.py \
  --data data/AI_sample_CAD \
  --gt ground_truth/sample_ground_truth.json
```

### 5. Run the automated tests

```bash
python -m pytest -v -rs tests
```

**Validated test result:** 531 passed, 0 failed, in approximately 60 seconds on the development environment.

## Generated Outputs

For each inspected photograph, the system generates:

| Output | Description |
|---|---|
| `1_present.jpg` | Present components highlighted in green. |
| `2_absent.jpg` | Absent components highlighted in red. |
| `3_overview.jpg` | Combined inspection overview and component status list. |
| `report.json` | Structured per-component inspection results. |
| `report.csv` | Tabular component-level inspection results. |
| `crops/` | Close-up CAD and real-image component comparisons. |

Additional batch outputs include:

- `index.html` – browsable HTML inspection report.
- `summary.csv` – batch-level summary.

The report includes classification, evidence metadata, coverage, sector support, review reasons, and relevant geometric measurements.

## Testing and Validation

The test suite covers:

- Input validation and invalid image handling.
- Configuration schema and parameter validation.
- Geometric matching and contour-boundary behaviour.
- Global registration regression.
- Synthetic missing-part and occlusion scenarios.
- Evidence category and threshold behaviour.
- Classification invariance under uncertainty assessment.
- JSON, CSV, HTML, and empty-batch report generation.
- Frozen regression checks and adversarial mutation tests.

The frozen regression suite contains 160 records. Stage 6 validation also checked that existing results and dataset artefacts were preserved.

## Limitations

The current prototype has several important limitations:

1. **Limited evaluation data:** Thresholds were tuned on the supplied five photographs. Independent real-world validation is still required.
2. **Viewpoint dependency:** The real photograph must approximately match the CAD render's viewpoint.
3. **Occlusion:** Fully hidden components cannot be verified from a single view.
4. **Visual decoys:** A photo-realistic object that resembles the expected component can still produce a false positive.
5. **Sibling dependency:** The appearance cue is less useful for unique components without enough comparable instances.
6. **No extra-part detection:** The current system checks CAD-listed components; it does not comprehensively identify additional unlisted components.
7. **PS2 measurement:** Calibrated millimetre-level dimensional and tolerance verification remains proposed work.

## Future Improvements

- Add a learned component-level verification model.
- Introduce segmentation-assisted silhouette comparison.
- Expand evaluation using independent real-world assembly datasets.
- Improve decoy rejection and partial-occlusion handling.
- Add multi-view inspection for hidden components.
- Implement camera calibration and 3D pose estimation.
- Integrate dimensional measurements and GD&T tolerance checks.
- Develop a production-ready inspection dashboard and traceable reporting workflow.

## Documentation

- [PS1 – Technical Approach](docs/PS1_Approach.md)
- [PS2 – Location and Dimension Verification Architecture](docs/PS2_Architecture.md)
- [VizExperts Solution Report](docs/VizExperts_Solution_Report.pdf)

---

## Author

**Priyanshu Ranjan**

B.Tech – Computer Science and Engineering (AI & ML)

[GitHub Profile](https://github.com/priyanshuranjan02)

---

*Developed as a VizExperts assignment submission.*
