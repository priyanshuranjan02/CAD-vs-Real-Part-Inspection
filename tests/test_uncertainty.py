"""Behavioral tests for the Stage 6 evidence metadata.

Evidence describes support for a classification. It is not a calibrated probability and
must never change PRESENT / ABSENT / NOT_VISIBLE.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import cv2

from cadinspect.detector import (
    ABSENT, NOT_VISIBLE, PRESENT, Config, PartResult, inspect,
    _assess_evidence, _sector_ratios,
)
from synthetic import make_scene


def _part(status, *, edge=0.9, peer=0.1, coverage=1.0,
          sectors=(0.0, 0.0, 0.0, 0.0), support=0.0):
    return PartResult("p", 1, "p", status, None, "", 100, 100, None,
                      edge_ratio=edge, peer_distance=peer,
                      contour_coverage=coverage,
                      sector_ratios=list(sectors) if sectors is not None else None,
                      outline_support=support)


def _assess(part, cfg=None, samples=16):
    _assess_evidence(part, cfg or Config(), samples)
    return part


def test_sector_ratios_adapt_count_and_enforce_minimum_samples():
    angles = np.linspace(-np.pi, np.pi, 40, endpoint=False)
    tpl = SimpleNamespace(xs=np.cos(angles), ys=np.sin(angles), cx=0.0, cy=0.0)
    # 40 samples at 4 per sector permits 8 sectors; 20 samples permits 5.
    assert len(_sector_ratios(tpl, np.ones(40), 8, 4, 1.0)) == 8
    short_angles = angles[:20]
    short_tpl = SimpleNamespace(xs=np.cos(short_angles), ys=np.sin(short_angles), cx=0.0, cy=0.0)
    assert len(_sector_ratios(short_tpl, np.ones(20), 8, 4, 1.0)) == 5
    assert _sector_ratios(tpl, np.ones(7), 8, 4, 1.0) is None


def test_sector_ratios_empty_sectors_are_none_and_need_three_populated():
    # Points only occupy three angular sectors. They are represented without inventing support.
    centers = [-np.pi + 0.1, -np.pi + 2.5 * 2 * np.pi / 8, -np.pi + 5.5 * 2 * np.pi / 8]
    angles = np.repeat(centers, 8)
    tpl = SimpleNamespace(xs=np.cos(angles), ys=np.sin(angles), cx=0.0, cy=0.0)
    got = _sector_ratios(tpl, np.ones(len(angles)), 8, 2, 1.0)
    assert got is not None
    assert sum(v is None for v in got) >= 5
    assert sum(v is not None for v in got) >= 3


def test_sector_ratios_cap_each_response_at_one_point_five():
    angles = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    tpl = SimpleNamespace(xs=np.cos(angles), ys=np.sin(angles), cx=0.0, cy=0.0)
    got = _sector_ratios(tpl, np.full(32, 8.0), 8, 2, 2.0)
    assert got == [1.5] * 8


@pytest.mark.parametrize("resp", [None, np.array([])])
def test_sector_ratios_empty_responses_return_none(resp):
    tpl = SimpleNamespace(xs=np.ones(8), ys=np.zeros(8), cx=0.0, cy=0.0)
    assert _sector_ratios(tpl, resp, 8, 1, 1.0) is None


def test_sector_ratios_mismatched_samples_return_none():
    tpl = SimpleNamespace(xs=np.ones(8), ys=np.zeros(8), cx=0.0, cy=0.0)
    assert _sector_ratios(tpl, np.ones(7), 8, 1, 1.0) is None
    assert _sector_ratios(tpl, np.ones((8, 1)), 8, 1, 1.0) is None
    assert _sector_ratios(tpl, np.ones(8), 8, 1, 0.0) is None


@pytest.mark.parametrize("status,edge,peer,support,expected,review", [
    (PRESENT, 0.90, 0.10, 0.00, "strong_presence", False),
    (PRESENT, 0.90, None, 0.00, "presence_edges_only", True),
    (PRESENT, 0.70, 0.10, 0.00, "marginal_presence", True),
    (ABSENT, 0.20, 0.10, 0.00, "strong_absence", False),
    (ABSENT, 0.55, 0.10, 0.00, "marginal_absence", True),
    (ABSENT, 0.50, 0.10, 0.25, "possible_occlusion", True),
    (ABSENT, 0.80, 0.60, 0.00, "conflicting_cues", True),
])
def test_evidence_categories(status, edge, peer, support, expected, review):
    p = _assess(_part(status, edge=edge, peer=peer, support=support))
    assert p.evidence == expected
    assert p.needs_review is review
    assert (bool(p.review_reasons)) is review


def test_insufficient_coverage_precedes_short_outline_evidence():
    p = _assess(_part(PRESENT, coverage=0.89, sectors=None))
    assert p.evidence == "insufficient_coverage"
    assert p.needs_review and "frame" in p.review_reasons[0]


def test_insufficient_evidence_when_sector_information_is_unavailable():
    p = _assess(_part(ABSENT, sectors=None))
    assert p.evidence == "insufficient_evidence"
    assert p.needs_review and "samples" in p.review_reasons[0]


def test_missing_outline_support_is_treated_as_insufficient_evidence():
    p = _part(ABSENT, sectors=[None, None, None], support=None)
    _assess(p)
    assert p.evidence == "insufficient_evidence" and p.needs_review


def test_threshold_equalities_are_not_marginal_and_occlusion_equality_counts():
    cfg = Config(review_margin_softness_mult=2.0)
    edge_boundary = cfg.edge_ratio_threshold + 2 * cfg.edge_ratio_softness
    p = _assess(_part(PRESENT, edge=edge_boundary), cfg)
    assert p.evidence == "strong_presence"
    p = _assess(_part(ABSENT, edge=cfg.edge_ratio_threshold - 2 * cfg.edge_ratio_softness), cfg)
    assert p.evidence == "strong_absence"
    p = _assess(_part(ABSENT, edge=0.5, support=cfg.occlusion_min_supported_fraction), cfg)
    assert p.evidence == "possible_occlusion"


def test_coverage_and_peer_margin_equalities_are_not_flagged():
    cfg = Config()
    p = _assess(_part(PRESENT, coverage=cfg.review_min_coverage,
                       peer=cfg.peer_distance_threshold - 2 * cfg.peer_softness,
                       edge=0.95), cfg)
    assert p.evidence == "strong_presence" and not p.needs_review


def test_zero_review_margin_keeps_clear_threshold_decisions_confident():
    cfg = Config(review_margin_softness_mult=0.0)
    assert _assess(_part(PRESENT, edge=0.9), cfg).evidence == "strong_presence"
    assert _assess(_part(ABSENT, edge=0.2), cfg).evidence == "strong_absence"


def test_confident_absence_is_not_automatically_flagged():
    p = _assess(_part(ABSENT, edge=0.1, support=0.0))
    assert p.status == ABSENT and p.evidence == "strong_absence" and not p.needs_review


def test_assessment_never_changes_classification_status():
    for status in (PRESENT, ABSENT, NOT_VISIBLE):
        p = _assess(_part(status))
        assert p.status == status


def test_not_visible_is_not_reviewed_or_relabelled():
    p = _assess(_part(NOT_VISIBLE, sectors=None, coverage=None))
    assert p.status == NOT_VISIBLE
    assert p.evidence == "not_visible"
    assert not p.needs_review and p.review_reasons == []


def test_review_reasons_identify_nearby_edge_and_peer_limits():
    cfg = Config()
    p = _assess(_part(PRESENT, edge=0.70, peer=0.40), cfg)
    assert p.evidence == "marginal_presence"
    assert any("edge ratio" in reason for reason in p.review_reasons)
    assert any("sibling distance" in reason for reason in p.review_reasons)


def _scene_inputs():
    real, cad, labels, parts, expected = make_scene(0)
    part_map = [{"name": p["Name"], "value": p["StencilValue"]} for p in parts]
    return real, cad, labels, part_map, expected


def test_synthetic_visible_missing_and_empty_hole_scenarios():
    real, cad, labels, part_map, expected = _scene_inputs()
    res = inspect(real, cad, labels, part_map, Config(work_size=1200))
    by_name = {p.name: p for p in res.parts}
    assert by_name["washer_1"].status == PRESENT
    assert by_name["washer_1"].evidence == "strong_presence"
    assert by_name["washer_2"].status == ABSENT and "washer_2" in expected
    assert by_name["washer_2"].evidence == "strong_absence"
    assert not by_name["washer_2"].needs_review
    assert by_name["bolt_5"].status == ABSENT  # known empty-hole case


def test_synthetic_partial_occlusion_retains_localised_evidence():
    real, cad, labels, part_map, _ = _scene_inputs()
    # Neutral plate-colored occluder hides part of the first washer outline.
    cv2.rectangle(real, (260, 250), (330, 310), (128, 128, 125), -1)
    res = inspect(real, cad, labels, part_map, Config(work_size=1200))
    washer = next(p for p in res.parts if p.name == "washer_1")
    assert washer.status == PRESENT
    assert washer.outline_support is not None and 0 < washer.outline_support < 1
    # This scene retains enough global edge/peer support to remain confident. The local sector
    # metadata records the gap; partial coverage alone is not treated as proof of absence.


def test_synthetic_heavy_occlusion_is_flagged_as_possible_occlusion():
    real, cad, labels, part_map, _ = _scene_inputs()
    cx, cy = 330, 280
    angles = np.deg2rad(np.linspace(-90, 180, 80))  # cover three quarters of the washer outline
    arc = np.column_stack([cx + 80 * np.cos(angles), cy + 80 * np.sin(angles)]).round().astype(np.int32)
    cv2.fillPoly(real, [np.vstack([[cx, cy], arc])], (128, 128, 125))
    res = inspect(real, cad, labels, part_map, Config(work_size=1200))
    washer = next(p for p in res.parts if p.name == "washer_1")
    assert washer.status == ABSENT
    assert washer.evidence == "possible_occlusion" and washer.needs_review
    assert washer.outline_support >= Config().occlusion_min_supported_fraction


def test_synthetic_concentric_decoy_causes_review_instead_of_confident_absence():
    real, cad, labels, part_map, _ = _scene_inputs()
    # Concentric dark rings resemble the missing washer boundary but differ photometrically.
    for radius, colour in ((62, (70, 70, 70)), (45, (90, 90, 90)), (25, (70, 70, 70))):
        cv2.circle(real, (870, 280), radius, colour, 3, cv2.LINE_AA)
    res = inspect(real, cad, labels, part_map, Config(work_size=1200))
    by_name = {p.name: p for p in res.parts}
    for name in ("washer_2", "bolt_2"):
        assert by_name[name].status == ABSENT
        assert by_name[name].needs_review
        assert by_name[name].evidence in {"conflicting_cues", "possible_occlusion", "marginal_absence"}


def test_edge_rich_decoy_for_unique_part_is_flagged_without_changing_status():
    # There are no sibling parts to challenge the false circular edges. The geometric status remains
    # PRESENT for compatibility, but single-cue evidence must ask for review.
    labels = np.zeros((300, 300), np.int32)
    cv2.circle(labels, (150, 150), 65, 1, -1)
    cad = np.zeros((300, 300, 3), np.uint8)
    cad[labels == 1] = (40, 40, 40)
    real = np.full((300, 300, 3), 128, np.uint8)
    for radius, colour in ((65, (30, 30, 30)), (48, (50, 50, 50)), (30, (30, 30, 30))):
        cv2.circle(real, (150, 150), radius, colour, 3, cv2.LINE_AA)
    cfg = Config(work_size=300, alignment_coarse_size=200, global_alignment=False, rotations_deg=(0,))
    result = inspect(real, cad, labels, [{"name": "unique_part", "value": 1}], cfg)
    part = result.parts[0]
    assert part.status == PRESENT
    assert part.evidence == "presence_edges_only" and part.needs_review
    assert "no comparable sibling" in part.review_reasons[0]


def test_inspect_populates_sector_metadata_for_visible_parts():
    real, cad, labels, part_map, _ = _scene_inputs()
    res = inspect(real, cad, labels, part_map, Config(work_size=1200))
    visible = [p for p in res.parts if p.status != NOT_VISIBLE]
    assert visible
    assert all(p.sector_ratios is not None for p in visible)
