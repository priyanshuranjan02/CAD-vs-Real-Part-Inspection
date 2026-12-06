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

# Evidence categories (PartResult.evidence). They describe how strongly the photo supports the status;
# they are NOT probabilities and are not calibrated against labelled data.
EVIDENCE_NO_REVIEW = ("strong_presence", "strong_absence", "not_visible")
EVIDENCE_ALL = EVIDENCE_NO_REVIEW + ("marginal_presence", "marginal_absence", "possible_occlusion",
                                     "conflicting_cues", "insufficient_coverage", "insufficient_evidence")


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
    # --- uncertainty metadata (never changes PRESENT/ABSENT/NOT_VISIBLE) ---
    review_margin_softness_mult: float = 2.0   # "marginal" = within this many softnesses of a threshold
    review_min_coverage: float = 0.9           # in-frame outline fraction below which a decision is flagged
    outline_sectors: int = 8                   # angular sectors used to localise the outline support
    outline_min_samples_per_sector: int = 4    # fewer samples per sector -> fewer sectors for short outlines
    occlusion_min_supported_fraction: float = 0.25   # ABSENT + at least this share of sectors supported => possible occlusion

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
    """Result for one part of the json.

    ``presence_score`` = sigmoid((edge_ratio - T_e) / s_e) * sigmoid((T_p - peer_distance) / s_p), where the
    second factor is 1 when fewer than ``peer_min_count`` siblings exist. It is a *heuristic detection score*
    in [0, 1] that grows with the evidence for presence; it is not a probability, is not calibrated against
    labelled data and must not be read as a percentage likelihood. The classification itself uses the hard
    thresholds (edge_ratio >= T_e and peer_distance <= T_p). How much evidence supports that classification
    is described separately by ``evidence`` / ``needs_review`` / ``review_reasons`` (a score of 0.9 for a part
    with no siblings is edge evidence only; see ``evidence``).
    """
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
    # --- uncertainty metadata: how much visual evidence supports the status (status itself is unchanged) ---
    evidence: str = "not_visible"              # see EVIDENCE_* below
    needs_review: bool = False                 # True when the evidence is marginal, conflicting or insufficient
    review_reasons: List[str] = field(default_factory=list)
    outline_support: Optional[float] = None    # fraction of outline sectors whose edge ratio passes the threshold
    sector_ratios: Optional[List[float]] = None  # edge ratio per outline sector (template frame, from -pi)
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

    def review_counts(self) -> Dict[str, int]:
        """Decisions flagged for human review, per status (NOT_VISIBLE parts are never flagged: they
        are a viewpoint limitation, not a doubtful decision)."""
        c = {PRESENT: 0, ABSENT: 0, NOT_VISIBLE: 0}
        for p in self.parts:
            c[p.status] += int(p.needs_review)
        return c


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _sector_ratios(tpl, resp: Optional[np.ndarray], n_sectors: int, min_per_sector: int,
                   ref: float) -> Optional[List[Optional[float]]]:
    """Edge ratio (as for the whole outline) for each angular sector of the outline.

    Sectors are taken around the part centroid in the template frame, starting at -pi. Short outlines use
    fewer sectors (>= ``min_per_sector`` samples each); None if fewer than 3 sectors are possible. Sectors
    without samples are None. Out-of-frame samples count as zero (as in the whole-outline score).
    """
    if resp is None:
        return None
    resp = np.asarray(resp)
    xs, ys = np.asarray(tpl.xs), np.asarray(tpl.ys)
    if (resp.ndim != 1 or resp.size == 0 or xs.ndim != 1 or ys.ndim != 1
            or len(xs) != len(ys) or len(resp) != len(xs)
            or not np.isfinite(ref) or ref <= 0 or n_sectors < 3):
        return None
    min_per_sector = max(1, min_per_sector)
    k = min(n_sectors, len(resp) // min_per_sector)
    if k < 3:
        return None
    ang = np.arctan2(ys - tpl.cy, xs - tpl.cx)
    idx = np.minimum(((ang + np.pi) / (2 * np.pi) * k).astype(int), k - 1)
    out: List[Optional[float]] = []
    for j in range(k):
        m = idx == j
        out.append(float(min(resp[m].mean() / ref, 1.5)) if int(m.sum()) >= min_per_sector else None)
    return out if sum(x is not None for x in out) >= 3 else None


def _assess_evidence(r: PartResult, cfg: "Config", n_samples: int) -> None:
    """Fill evidence / needs_review / review_reasons. Only describes how well the photo supports
    ``r.status``; it never changes the status. Thresholds are the detector's own (edge ratio, sibling
    distance) plus a margin of ``review_margin_softness_mult`` sigmoid softnesses.
    """
    if r.status == NOT_VISIBLE:
        r.evidence = "not_visible"
        r.needs_review = False
        r.review_reasons = []
        return
    thr, thr_p = cfg.edge_ratio_threshold, cfg.peer_distance_threshold
    m_e = cfg.review_margin_softness_mult * cfg.edge_ratio_softness
    m_p = cfg.review_margin_softness_mult * cfg.peer_softness
    er, pd, cov = r.edge_ratio, r.peer_distance, r.contour_coverage
    reasons: List[str] = []
    if cov is not None and cov < cfg.review_min_coverage:
        ev = "insufficient_coverage"
        reasons.append(f"only {cov:.0%} of the fitted outline lies inside the photo (review below "
                       f"{cfg.review_min_coverage:.0%}); the part may be cut off by the frame")
    elif r.sector_ratios is None or r.outline_support is None:
        ev = "insufficient_evidence"
        reasons.append(f"the outline has only {n_samples} samples at the working resolution, too few to "
                       "localise the evidence along it")
    elif r.status == PRESENT:
        if er < thr + m_e:
            reasons.append(f"edge ratio {er:.2f} is within {m_e:.2f} of the {thr:.2f} threshold")
        if pd is not None and pd > thr_p - m_p:
            reasons.append(f"sibling distance {pd:.2f} is within {m_p:.2f} of the {thr_p:.2f} limit")
        if pd is None and not reasons:
            ev = "presence_edges_only"
            reasons.append("no comparable sibling appearance evidence is available; presence rests on outline edges alone")
        else:
            ev = "marginal_presence" if reasons else "strong_presence"
    else:  # ABSENT
        geo_ok = er >= thr
        if geo_ok:      # edges match the CAD outline, the appearance check disagrees
            ev = "conflicting_cues"
            reasons.append(f"outline edges match (ratio {er:.2f}) but the appearance differs from sibling parts "
                           f"(distance {pd:.2f} > {thr_p:.2f}): the two cues disagree")
        else:
            ratios = [x for x in r.sector_ratios if x is not None]
            n_ok = sum(x >= thr for x in ratios)
            if r.outline_support >= cfg.occlusion_min_supported_fraction:
                ev = "possible_occlusion"
                reasons.append(f"{n_ok} of {len(ratios)} outline sectors still match the CAD outline although the "
                               "whole outline does not: the part may be partly covered or damaged rather than missing")
                if er > thr - m_e:
                    reasons.append(f"edge ratio {er:.2f} is also only {thr - er:.2f} below the {thr:.2f} threshold")
            elif er > thr - m_e:
                ev = "marginal_absence"
                reasons.append(f"edge ratio {er:.2f} is only {thr - er:.2f} below the {thr:.2f} threshold")
            else:
                ev = "strong_absence"
    r.evidence, r.review_reasons = ev, reasons
    r.needs_review = ev not in EVIDENCE_NO_REVIEW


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

    # ---- pass 3: uncertainty metadata (describes the evidence; never changes a status) -----
    for i, w in work.items():
        r = results[i]
        ratios = _sector_ratios(w["tpl"], w["pose"].sample_resp, cfg.outline_sectors,
                                cfg.outline_min_samples_per_sector, ref)
        if ratios is not None:
            valid = [x for x in ratios if x is not None]
            r.sector_ratios = [None if x is None else round(x, 3) for x in ratios]
            r.outline_support = sum(x >= cfg.edge_ratio_threshold for x in valid) / len(valid)
        _assess_evidence(r, cfg, len(w["tpl"].xs))
    return InspectionResult(results, regions, real, info)
