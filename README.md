# CAD vs Real: Part Presence Inspection

VizExperts assignment submission.

| | Deliverable | Where |
|---|---|---|
| **Problem Statement 1** | Working code: is every part listed in the json present in the real photo? Present parts are highlighted in the CAD and real images; absent parts are highlighted in the real image. | `inspect_parts.py`, `src/cadinspect/`, results in `results/` |
| **Problem Statement 2** | High-level architecture for checking that present parts are at the correct **location** and have the correct **dimensions** | [`docs/PS2_Architecture.md`](docs/PS2_Architecture.md) |
| Method details | How PS1 works, results, limitations | [`docs/PS1_Approach.md`](docs/PS1_Approach.md) |
| Report (PDF) | PS1 approach + results and the PS2 architecture in one document | [`docs/VizExperts_Solution_Report.pdf`](docs/VizExperts_Solution_Report.pdf) |

![overview](docs/images/overview_TestImage.jpg)
*`BG_00_TestImage.png`: the top-right bolt and washer were removed. Green = present, red = absent; the right column lists every part in the json.*

---

## Results on the provided sample data

| Real image | Scenario | Detected ABSENT | Correct |
|---|---|---|:---:|
| `AI_sample_CAD/BG_00.png` | complete assembly | – | ✅ |
| `AI_sample_CAD/BG_00_TestImage.png` | top-right bolt + washer removed | `large_washer_1`, `hex nut style 1 gradeab_iso-7_BRep_1.021` | ✅ |
| `AI_sample_CAD/BG_00_TestImage2.png` | top-right bolt + washer moved (still present) | – | ✅ |
| `AI_sample_CAD/BG_00_TestImage3.png` | top-left bolt head removed (scribbled), washer kept | `hex nut style 1 gradeab_iso-7_BRep_1.017` | ✅ |
| `TestCase2/BG_00.png` | two upper plate bolts missing | `Bolts_M8_2`, `Bolts_M8_1` | ✅ |

There are 64 part decisions over 5 images, with 0 errors (`results/evaluation.md`). Parts that are hidden in the CAD view (18 of 32 in the sample) are reported as **NOT VISIBLE**: a single photo cannot verify them, so the code does not guess.

> The thresholds were tuned on these images, so treat this as "works on the given cases". It is not an accuracy estimate for new products. The same thresholds also pass an independent synthetic test (`tests/`). See *Limitations* in `docs/PS1_Approach.md`.

## How it works (short)

1. **Part regions:** the stencil mask is decoded into one clean mask per json part. Thin seam pixels along part borders are removed, and hidden parts are marked `NOT_VISIBLE`.
2. **Global alignment:** all part outlines are matched together to the photo's edges to correct the small shift/zoom between render and photo.
3. **Geometric cue:** each part's CAD outline is matched to oriented photo edges (LINE-MOD style) with a local shift/rotation search, then normalised per image. A missing part leaves no edges, or the wrong shape (an empty hole), where its outline should be.
4. **Photometric cue:** the part is compared with sibling instances of the same type (for example the other washers). This catches spots covered by clutter that happens to have edges.
5. **Decision:** `PRESENT` / `ABSENT` / `NOT_VISIBLE`, with a presence score and a plain-English reason.

The CAD render and the photo look completely different (colours, materials, background), so the method compares **geometry** rather than appearance. Details are in [`docs/PS1_Approach.md`](docs/PS1_Approach.md).

## Setup

Python 3.9+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The data is not included, to keep the zip small. Copy the provided sample folder into `data/`:

```
data/
└── AI_sample_CAD/
    ├── BG_00.png  BG_00_TestImage.png  BG_00_TestImage2.png  BG_00_TestImage3.png
    ├── FG_00.png  Mask_00_00.bmp  0000.json
    └── TestCase2/
        └── BG_00.png  FG_00.png  Mask_00_00.bmp  0000.json
```

## Run

```bash
# every sample found under the folder (recursive); writes results/ + results/index.html
python inspect_parts.py --data data/AI_sample_CAD --out results

# explicit files (the naming used in the brief also works)
python inspect_parts.py --real part_Real.jpeg --cad part_CAD.png \
       --mask part_Mask.png --json part_PartNamesToPixelMap.json --out results

# also pop up the result figures in a window
python inspect_parts.py --data data/AI_sample_CAD --out results --show

# score against the hand-labelled ground truth
python evaluate.py --data data/AI_sample_CAD --gt ground_truth/sample_ground_truth.json

# tests (synthetic scene + input handling; also the sample data if present)
python -m pytest -q tests
```

File discovery accepts both naming conventions: `<id>_Real / _CAD / _Mask / _PartNamesToPixelMap.json` from the brief, and `BG_* / FG_* / Mask_* / *.json` from the sample folder. Any number of real photos can share one CAD reference.

## Outputs (per real image, in `results/<sample>/<image>/`)

| File | Content |
|---|---|
| `1_present.jpg` | **Present parts** highlighted in green on the CAD render **and** the real photo (fitted pose) |
| `2_absent.jpg` | **Absent parts** highlighted in red: hatched on the real photo, where they should be; on the CAD render, what is missing |
| `3_overview.jpg` | Both together, plus the full part list with status and score |
| `report.json` / `report.csv` | Per part: status, presence score, edge ratio, sibling distance, fitted offset, reason |
| `crops/` | CAD vs real close-up of every visible part |

`results/index.html` collects everything in one browsable report. `results/summary.csv` gives one line per image.

## Project layout

```
inspect_parts.py          CLI entry point
evaluate.py               accuracy vs ground truth
config/default.json       all thresholds / parameters
src/cadinspect/
  io_utils.py             file discovery, mask + json decoding
  parts.py                part regions, seam cleaning, part-type keys
  edges.py                oriented-edge maps, contour templates, pose search
  align.py                global CAD->photo alignment refinement
  detector.py             two-cue decision logic  (core of PS1)
  visualize.py            figures
  report.py               JSON / CSV / HTML
  pipeline.py             orchestration
ground_truth/             hand labels for the sample images
tests/                    pytest suite (synthetic end-to-end + I/O)
docs/                     PS1 approach, PS2 architecture, diagrams, PDF report
results/                  outputs generated on the sample data
```

Dependencies: `numpy`, `opencv-python-headless`, `Pillow`. No GPU or deep-learning framework is needed. Runtime is about 8–15 s per 12 MP photo on one CPU core, depending on the machine. The DejaVu fonts in `src/cadinspect/assets` are bundled for the figure labels; their licence is included in that folder.
