"""Part presence detection: CAD render + stencil mask + part list vs. a real photo.

Decision logic (per part listed in the json)
--------------------------------------------
NOT_VISIBLE  The part has no (or only a few seam) pixels in the CAD mask,
             i.e. it is hidden in this camera view, so the photo cannot
             confirm or deny it.

For every visible part two independent cues are computed:

1. Geometric cue - contour edge support.
   Oriented-edge (LINE-MOD style) match of the part's CAD outline against the
   photo, searching a small window of shift / in-plane rotation to absorb
   registration error and arbitrary bolt-head rotation. The raw score is
   normalised by a robust per-image reference (75th percentile over all
   small parts) so the threshold does not depend on lighting / image
   contrast. A missing part leaves no edges where its outline should be
   (painted / plain surface) or edges of a different shape (an empty hole).

2. Photometric cue - consistency with sibling parts.
   Instances of the same part type (e.g. the five large washers) should
   look alike in one photo. The Lab colour histogram inside the fitted part
   outline is compared with the histograms of siblings that passed cue 1;
   the distance to the closest sibling is used. This catches the case where the spot is covered by clutter or
   markings that happen to contain edges (cue 1 can be fooled by those).

PRESENT  = cue 1 passes AND (cue 2 passes OR no siblings to compare with)
ABSENT   = otherwise
"""
from __future__ import annotations

import collections.abc
import dataclasses
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .align import refine_global_alignment
from .config_schema import RULES, ConfigError, raise_if_problems, unknown_key_problems, validate_values
from .edges import contour_template, gradient_field, pose_matrix, pose_search
from .parts import PartRegion, extract_regions
from .validation import validate_inputs

PRESENT, ABSENT, NOT_VISIBLE = "PRESENT", "ABSENT", "NOT_VISIBLE"


@dataclass
class Config:
    work_size: int = 2000              # long side (px) of the working resolution
    min_area_frac: float = 2e-5        # min visible area of a part (fraction of image)
    min_work_pixels: int = 25          # min part area at working resolution
    large_part_frac: float = 0.05      # parts larger than this are "structural" (no rotation search)
    search_radius_frac: float = 0.25   # translation search radius / part equivalent diameter
    search_radius_min: int = 4
    search_radius_max: int = 20
    large_part_radius: int = 6
    rotations_deg: tuple = (-30, -20, -10, 0, 10, 20, 30)
    edge_norm_percentile: float = 97.0
    orientation_bins: int = 16
    orientation_selectivity: int = 8
    response_spread: int = 3
    reference_percentile: float = 75.0
    fallback_reference: float = 0.5
    edge_ratio_threshold: float = 0.62
    edge_ratio_softness: float = 0.06
    peer_min_count: int = 2
    peer_area_ratio: float = 2.0
    peer_distance_threshold: float = 0.47
    peer_softness: float = 0.05
    global_alignment: bool = True
    min_contour_coverage: float = 0.6          # poses with less of the outline inside the photo are rejected
    global_rotation_max_deg: float = 5.0       # bounded global in-plane rotation search (+-)
    global_rotation_step_deg: float = 1.0      # coarse rotation grid step
    global_rotation_min_gain: float = 0.01     # rotation must beat the best 0-deg fit by this much
    alignment_coarse_size: int = 400           # long side (px) of the coarse alignment stage
    aspect_ratio_tolerance: float = 0.01       # max relative aspect-ratio difference photo vs CAD render
    min_image_side: int = 64                   # images with a shorter side than this are rejected

    def __post_init__(self):
        defaults = {f.name: f.default for f in dataclasses.fields(self)}
        values, problems = validate_values({f: getattr(self, f) for f in defaults}, defaults)
        raise_if_problems(problems)                      # never silently fall back to defaults
        for k, v in values.items():
            object.__setattr__(self, k, v)

    @classmethod
    def from_dict(cls, d: Dict) -> "Config":
        """Build a validated Config from a mapping (e.g. parsed JSON).

        Unknown keys are rejected (keys starting with ``_`` are comments), values are range- and
        type-checked, and all problems are reported together in one ``ConfigError``.
        """
        if not isinstance(d, collections.abc.Mapping):
            raise ConfigError(f"Invalid configuration: expected a JSON object of parameter values, got {type(d).__name__}.")
        defaults = {f.name: f.default for f in dataclasses.fields(cls)}
        problems = unknown_key_problems([k for k in d if k not in defaults], defaults)
        known = {k: v for k, v in d.items() if k in defaults}
        values, more = validate_values({**defaults, **known}, defaults)
        raise_if_problems(problems + more)
        return cls(**{k: values[k] for k in known})

    @classmethod
    def from_file(cls, path) -> "Config":
        """Load and validate a JSON config file; a missing or malformed file is an error."""
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"Configuration file not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise ConfigError(f"Configuration file is not valid JSON ({e}): {path}") from e
        try:
            return cls.from_dict(data)
        except ConfigError as e:
            raise ConfigError(f"{e}\n  (in {path})") from None


assert set(RULES) == {f.name for f in dataclasses.fields(Config)}, "every Config field needs a validation rule"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.json"


def resolve_config(path: Optional[Path] = None) -> Config:
    """Config for the command-line tools. An explicitly requested file must exist and be valid; with no
    request the shipped config/default.json is used (or the built-in defaults if it is not present)."""
    if path is not None:
        return Config.from_file(path)
    return Config.from_file(DEFAULT_CONFIG_PATH) if DEFAULT_CONFIG_PATH.is_file() else Config()


@dataclass
class PartResult:
    name: str
    stencil_value: int
    type_key: str
    status: str
    presence_score: Optional[float]
    reason: str
    cad_visible_pixels: int
    cad_raw_pixels: int
    bbox: Optional[tuple]
    edge_support: Optional[float] = None
    edge_ratio: Optional[float] = None
    peer_distance: Optional[float] = None
    n_peers: int = 0
    contour_coverage: Optional[float] = None   # fraction of the fitted outline inside the photo frame
    dx_px: Optional[float] = None
    dy_px: Optional[float] = None
    rot_deg: Optional[float] = None
    # internal (not serialised)
    _pose: Optional[tuple] = field(default=None, repr=False)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d.pop("_pose", None)
        for k, v in list(d.items()):
            if isinstance(v, float):
                d[k] = round(v, 4)
        return d


@dataclass
class InspectionResult:
    parts: List[PartResult]
    regions: List[PartRegion]
    real_aligned: Optional[np.ndarray]
    info: Dict

    def release_images(self) -> None:
        """Drop the image-sized data (part masks, aligned photo) once the figures are
        rendered; ``parts``, ``info`` and the reports stay available. Keeps batch runs
        from accumulating hundreds of MB per processed photo."""
        self.regions = []
        self.real_aligned = None

    def counts(self) -> Dict[str, int]:
        c = {PRESENT: 0, ABSENT: 0, NOT_VISIBLE: 0}
        for p in self.parts:
            c[p.status] += 1
        return c


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _lab_hist(lab: np.ndarray, m: np.ndarray) -> Optional[np.ndarray]:
    px = lab[m > 0]
    if len(px) < 20:
        return None
    h = np.concatenate([
        np.histogram(px[:, 0], 16, (0, 256))[0],
        np.histogram(px[:, 1], 8, (96, 160))[0],
        np.histogram(px[:, 2], 8, (96, 160))[0],
    ]).astype(np.float32)
    return h / h.sum()


def inspect(real: np.ndarray, cad: np.ndarray, labels: np.ndarray, part_map: List[Dict],
            cfg: Config = Config(), regions: Optional[List[PartRegion]] = None) -> InspectionResult:
    """Inspect one photo.

    ``regions`` may carry the result of ``extract_regions(labels, part_map, cfg.min_area_frac)``: it
    depends only on the CAD mask and part list, so batches of photos of the same CAD can compute it
    once (about 3 s at 12 MP). It is never modified. If omitted it is computed here.
    """
    info: Dict = {}
    # Fail early and clearly on unusable input (empty/tiny/incompatible images) -- see validation.py
    info["input_geometry"] = validate_inputs(real, cad, labels, cfg.aspect_ratio_tolerance, cfg.min_image_side)
    H, W = labels.shape
    info.update({"cad_size": [W, H], "real_size": [real.shape[1], real.shape[0]]})
    if real.shape[:2] != (H, W):
        real = cv2.resize(real, (W, H), interpolation=cv2.INTER_AREA)
        info["real_resized_to_cad"] = True

    if regions is None:
        regions = extract_regions(labels, part_map, cfg.min_area_frac)
    fg = (labels > 0).astype(np.uint8)

    if cfg.global_alignment:
        real, info["global_alignment"] = refine_global_alignment(
            real, regions, fg,
            max_rotation_deg=cfg.global_rotation_max_deg,
            rotation_step_deg=cfg.global_rotation_step_deg,
            rotation_min_gain=cfg.global_rotation_min_gain,
            coarse_size=cfg.alignment_coarse_size)

    s = cfg.work_size / max(H, W)
    ws = (int(round(W * s)), int(round(H * s)))
    real_w = cv2.resize(real, ws, interpolation=cv2.INTER_AREA)
    fg_w = cv2.resize(fg, ws, interpolation=cv2.INTER_NEAREST)
    gfield = gradient_field(real_w, fg_w, cfg.edge_norm_percentile)
    lab_w = cv2.cvtColor(real_w, cv2.COLOR_BGR2LAB)
    info["work_scale"] = round(s, 5)

    # ---- pass 1: geometric cue for every visible part -------------------------
    work: Dict[int, Dict] = {}
    results: List[PartResult] = []
    total_w = ws[0] * ws[1]
    for i, r in enumerate(regions):
        res = PartResult(r.name, r.value, r.type_key, NOT_VISIBLE, None, "", r.area, r.raw_pixels, r.bbox)
        results.append(res)
        if not r.visible:
            res.reason = ("not in CAD mask - hidden in this view" if r.raw_pixels == 0 else
                          f"only {r.raw_pixels} seam pixels in CAD mask - hidden in this view")
            continue
        mw = r.resized(ws)
        if mw.sum() < cfg.min_work_pixels:
            res.reason = "too small in this view to verify"
            continue
        tpl = contour_template(mw)
        eqd = 2.0 * np.sqrt(mw.sum() / np.pi)
        large = mw.sum() > cfg.large_part_frac * total_w
        if large:
            radius, rots = cfg.large_part_radius, (0,)
        else:
            radius = int(np.clip(cfg.search_radius_frac * eqd, cfg.search_radius_min, cfg.search_radius_max))
            rots = cfg.rotations_deg
        pm = pose_search(gfield, tpl, radius, rots, cfg.orientation_bins,
                         cfg.orientation_selectivity, cfg.response_spread, cfg.min_contour_coverage)
        A = pose_matrix(tpl.cx, tpl.cy, pm.dx, pm.dy, pm.rot)
        fitted = cv2.warpAffine(mw, A, ws, flags=cv2.INTER_NEAREST)
        fitted = cv2.erode(fitted, np.ones((3, 3), np.uint8))
        work[i] = {"large": large, "pose": pm, "tpl": tpl, "hist": _lab_hist(lab_w, fitted),
                   "area_w": int(mw.sum())}
        res.edge_support = pm.score
        res.contour_coverage = pm.coverage
        res.dx_px, res.dy_px, res.rot_deg = pm.dx / s, pm.dy / s, float(np.rad2deg(pm.rot))
        res._pose = (tpl.cx / s, tpl.cy / s, pm.dx / s, pm.dy / s, pm.rot)

    small_scores = [results[i].edge_support for i, w in work.items() if not w["large"]]
    if len(small_scores) >= 3:
        ref = float(np.percentile(small_scores, cfg.reference_percentile))
    else:
        ref = cfg.fallback_reference
    ref = max(ref, 0.15)
    info["edge_reference"] = round(ref, 4)

    geo_pass = {}
    for i in work:
        r = results[i]
        r.edge_ratio = min(r.edge_support / ref, 1.5)
        geo_pass[i] = r.edge_ratio >= cfg.edge_ratio_threshold

    # ---- pass 2: photometric sibling-consistency cue -------------------------
    for i, w in work.items():
        r = results[i]
        g_score = _sigmoid((r.edge_ratio - cfg.edge_ratio_threshold) / cfg.edge_ratio_softness)
        p_score = 1.0
        peers = [j for j in work if j != i and geo_pass[j]
                 and results[j].type_key == r.type_key
                 and 1.0 / cfg.peer_area_ratio <= work[j]["area_w"] / w["area_w"] <= cfg.peer_area_ratio
                 and work[j]["hist"] is not None]
        r.n_peers = len(peers)
        peer_ok = True
        if w["hist"] is not None and len(peers) >= cfg.peer_min_count:
            # distance to the *closest* sibling: a genuine part should closely
            # resemble at least one other instance, even if lighting varies
            # across the assembly.
            r.peer_distance = float(min(0.5 * np.abs(w["hist"] - work[j]["hist"]).sum() for j in peers))
            p_score = _sigmoid((cfg.peer_distance_threshold - r.peer_distance) / cfg.peer_softness)
            peer_ok = r.peer_distance <= cfg.peer_distance_threshold
        r.presence_score = g_score * p_score
        if geo_pass[i] and peer_ok:
            r.status = PRESENT
            r.reason = "outline edges found in photo"
            if r.peer_distance is not None:
                r.reason += f" and looks like its {r.n_peers} sibling(s)"
        else:
            r.status = ABSENT
            why = []
            if not geo_pass[i]:
                why.append(f"weak edge support along CAD outline ({r.edge_ratio:.2f} of reference)")
            if not peer_ok:
                why.append(f"appearance differs from sibling parts (distance {r.peer_distance:.2f})")
            r.reason = "; ".join(why)
    return InspectionResult(results, regions, real, info)
