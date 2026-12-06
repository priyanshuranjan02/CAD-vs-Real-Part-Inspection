"""Strict validation of detector configuration values.

Every ``Config`` field has a rule (type, range, meaning). Invalid values raise ``ConfigError`` that
lists *all* problems with the offending value, the allowed range and what the parameter means; values
are never silently replaced by defaults, unknown keys are rejected (with a did-you-mean hint), and
keys starting with ``_`` are treated as comments (``"_comment"`` in config/default.json).

The ranges are *validity* limits (values outside them cannot work or are meaningless), not tuned
recommendations; the recommended values are the defaults.
"""
from __future__ import annotations

import difflib
import math
import numbers
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


class ConfigError(ValueError):
    """The configuration is invalid (bad value, wrong type, unknown key, unreadable file)."""


@dataclass(frozen=True)
class Rule:
    kind: str                       # "int" | "float" | "bool"
    lo: Optional[float] = None
    hi: Optional[float] = None
    lo_open: bool = False           # True -> lo itself is not allowed
    hi_open: bool = False
    meaning: str = ""

    def range_text(self) -> str:
        if self.kind == "bool":
            return "true or false"
        lo = "-inf" if self.lo is None else f"{self.lo:g}"
        hi = "+inf" if self.hi is None else f"{self.hi:g}"
        return f"{'(' if self.lo_open else '['}{lo}, {hi}{')' if self.hi_open else ']'}" + \
               (" (integer)" if self.kind == "int" else "")


RULES: Dict[str, Rule] = {
    "work_size": Rule("int", 100, 10000, meaning="long side (px) of the working resolution"),
    "min_area_frac": Rule("float", 0, 0.1, meaning="minimum visible part area as a fraction of the image"),
    "min_work_pixels": Rule("int", 1, 10000, meaning="minimum part area (px) at the working resolution"),
    "large_part_frac": Rule("float", 0, 1, lo_open=True, meaning="parts larger than this image fraction are structural (no rotation search)"),
    "search_radius_frac": Rule("float", 0, 2, lo_open=True, meaning="translation search radius as a fraction of the part's equivalent diameter"),
    "search_radius_min": Rule("int", 1, 500, meaning="smallest translation search radius (px, working resolution)"),
    "search_radius_max": Rule("int", 1, 500, meaning="largest translation search radius (px, working resolution)"),
    "large_part_radius": Rule("int", 0, 500, meaning="translation search radius for structural parts (px)"),
    "rotations_deg": Rule("float", -90, 90, meaning="per-part rotation angles (degrees) searched for small parts"),
    "edge_norm_percentile": Rule("float", 0, 100, lo_open=True, meaning="percentile used to normalise photo gradient strength"),
    "orientation_bins": Rule("int", 4, 64, meaning="number of edge-orientation bins (half circle)"),
    "orientation_selectivity": Rule("int", 1, 64, meaning="exponent of the orientation tolerance |cos|^k (larger = stricter)"),
    "response_spread": Rule("int", 0, 20, meaning="pixels over which edge responses are spread (position tolerance)"),
    "reference_percentile": Rule("float", 0, 100, meaning="percentile of small-part edge supports used as the per-image reference"),
    "fallback_reference": Rule("float", 0, 10, lo_open=True, meaning="edge-support reference used when too few small parts exist"),
    "edge_ratio_threshold": Rule("float", 0, 2, lo_open=True, meaning="edge ratio (support / reference) required for geometric support"),
    "edge_ratio_softness": Rule("float", 0, 1, lo_open=True, meaning="sigmoid width of the edge-ratio term of the presence score"),
    "peer_min_count": Rule("int", 1, 100, meaning="minimum number of sibling parts needed to apply the appearance check"),
    "peer_area_ratio": Rule("float", 1, 100, meaning="siblings must have an area within this factor of the part"),
    "peer_distance_threshold": Rule("float", 0, 2, lo_open=True, meaning="maximum colour-histogram distance to the closest sibling"),
    "peer_softness": Rule("float", 0, 1, lo_open=True, meaning="sigmoid width of the sibling-distance term of the presence score"),
    "global_alignment": Rule("bool", meaning="refine global translation/scale/rotation before the per-part search"),
    "min_contour_coverage": Rule("float", 0, 1, meaning="poses with a smaller in-frame fraction of the outline are rejected"),
    "global_rotation_max_deg": Rule("float", 0, 30, meaning="global in-plane rotation searched: +- this many degrees (0 disables)"),
    "global_rotation_step_deg": Rule("float", 0.25, 30, meaning="step of the coarse global rotation grid (degrees)"),
    "global_rotation_min_gain": Rule("float", 0, 1, meaning="score gain a global rotation must achieve over the best 0-degree fit"),
    "alignment_coarse_size": Rule("int", 100, 4000, meaning="long side (px) of the coarse global-alignment stage"),
    "aspect_ratio_tolerance": Rule("float", 0, 0.5, meaning="maximum relative aspect-ratio difference between photo and CAD render"),
    "min_image_side": Rule("int", 16, 2048, meaning="images with a shorter side (px) are rejected"),
    "review_margin_softness_mult": Rule("float", 0, 10, meaning="a decision is 'marginal' (flagged for review) when a cue is within this many sigmoid softnesses of its threshold"),
    "review_min_coverage": Rule("float", 0, 1, meaning="decisions whose fitted outline has less than this in-frame fraction are flagged for review"),
    "outline_sectors": Rule("int", 3, 36, meaning="number of angular sectors the outline is split into to see where along it the support lies"),
    "outline_min_samples_per_sector": Rule("int", 1, 1000, meaning="minimum outline samples per sector; fewer sectors are used for short outlines"),
    "occlusion_min_supported_fraction": Rule("float", 0, 1, lo_open=True, meaning="an ABSENT part whose outline is supported in at least this fraction of sectors is flagged as possibly occluded"),
}

_MAX_ROTATIONS = 61


def _fmt(v: Any) -> str:
    r = repr(v)
    return r if len(r) <= 60 else r[:57] + "..."


def _check_scalar(name: str, v: Any, rule: Rule, default: Any) -> Tuple[Any, Optional[str]]:
    """Return (normalised value, problem or None)."""
    where = (f"'{name}' = {_fmt(v)}: {rule.meaning}. Allowed: {rule.range_text()}; default {default!r}.")
    if rule.kind == "bool":
        if not isinstance(v, bool):
            return v, f"{where} Got {type(v).__name__}, expected a JSON boolean (true/false)."
        return v, None
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        return v, f"{where} Got {type(v).__name__}, expected a number."
    if not math.isfinite(v):
        return v, f"{where} The value must be finite (not NaN/inf)."
    if rule.kind == "int":
        if not float(v).is_integer():
            return v, f"{where} The value must be a whole number."
        v = int(v)
    else:
        v = float(v)
    if rule.lo is not None and (v < rule.lo or (rule.lo_open and v == rule.lo)):
        return v, f"{where} The value is too small."
    if rule.hi is not None and (v > rule.hi or (rule.hi_open and v == rule.hi)):
        return v, f"{where} The value is too large."
    return v, None


def validate_values(values: Dict[str, Any], defaults: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Validate a full set of field values. Returns (normalised values, list of problems)."""
    out, problems, bad = dict(values), [], set()
    for name, rule in RULES.items():
        if name not in values:
            continue
        v = values[name]
        if name == "rotations_deg":
            if isinstance(v, (str, bytes)) or not isinstance(v, Sequence):
                problems.append(f"'rotations_deg' = {_fmt(v)}: {rule.meaning}. Expected a non-empty list of "
                                f"angles in degrees, e.g. [-30, -20, -10, 0, 10, 20, 30]; default {defaults[name]!r}.")
                bad.add(name)
                continue
            vals, errs = [], []
            for i, a in enumerate(v):
                nv, p = _check_scalar(f"rotations_deg[{i}]", a, rule, defaults[name])
                (errs if p else vals).append(p or nv)
            if not v:
                errs.append(f"'rotations_deg' = []: {rule.meaning}. The list must not be empty.")
            if len(v) > _MAX_ROTATIONS:
                errs.append(f"'rotations_deg' has {len(v)} entries; at most {_MAX_ROTATIONS} (the search cost grows linearly).")
            if not errs and len(set(vals)) != len(vals):
                errs.append(f"'rotations_deg' = {_fmt(list(v))}: angles must be unique.")
            if errs:
                problems += errs
                bad.add(name)
            else:
                out[name] = tuple(vals)
            continue
        nv, p = _check_scalar(name, v, rule, defaults[name])
        if p:
            problems.append(p)
            bad.add(name)
        else:
            out[name] = nv

    def ok(*names):
        return all(n in out and n not in bad for n in names)

    # cross-field consistency (only when the involved fields are individually valid)
    if ok("search_radius_min", "search_radius_max") and out["search_radius_min"] > out["search_radius_max"]:
        problems.append(f"'search_radius_min' ({out['search_radius_min']}) must not exceed "
                        f"'search_radius_max' ({out['search_radius_max']}).")
    if ok("global_rotation_max_deg", "global_rotation_step_deg") and out["global_rotation_max_deg"] > 0 \
            and out["global_rotation_step_deg"] > out["global_rotation_max_deg"]:
        problems.append(f"'global_rotation_step_deg' ({out['global_rotation_step_deg']}) must not exceed "
                        f"'global_rotation_max_deg' ({out['global_rotation_max_deg']}), otherwise the grid has no "
                        "non-zero angle.")
    if ok("alignment_coarse_size", "work_size") and out["alignment_coarse_size"] > out["work_size"]:
        problems.append(f"'alignment_coarse_size' ({out['alignment_coarse_size']}) must not exceed "
                        f"'work_size' ({out['work_size']}).")
    return out, problems


def unknown_key_problems(keys, known) -> List[str]:
    problems = []
    for k in keys:
        if isinstance(k, str) and k.startswith("_"):
            continue                                   # comment keys, e.g. "_comment"
        hint = difflib.get_close_matches(str(k), list(known), n=1, cutoff=0.6)
        problems.append(f"unknown configuration key {k!r}" + (f" (did you mean {hint[0]!r}?)" if hint else "")
                        + "; it would have no effect, so it is rejected.")
    return problems


def raise_if_problems(problems: List[str], source: str = "configuration") -> None:
    if problems:
        body = "\n".join(f"  - {p}" for p in problems)
        raise ConfigError(f"Invalid {source} ({len(problems)} problem{'s' if len(problems) != 1 else ''}):\n{body}")
