"""Contour samples outside the photo: counted as zero response, never clipped onto border pixels.

Earlier versions clipped out-of-frame samples to the nearest border pixel, so many samples re-used the
same border pixels and a pose pushed out of the frame could score artificially high. Now:
score = sum(in-frame responses) / (all samples); poses with too little of the outline in frame are
rejected; fully in-frame outlines score exactly as before.
"""
import cv2
import numpy as np
import pytest

from cadinspect import edges
from cadinspect.detector import ABSENT, PRESENT, Config, inspect
from synthetic import _hexagon

NB = 16


def _legacy_eval(R, tpl, ox, oy, offs_x, offs_y, rot):
    """The pre-fix implementation (clips out-of-frame samples to the border), kept as the reference."""
    n_bins, h, w = R.shape
    c, s = np.cos(rot), np.sin(rot)
    X0 = tpl.cx + c * (tpl.xs - tpl.cx) - s * (tpl.ys - tpl.cy) - ox
    Y0 = tpl.cy + s * (tpl.xs - tpl.cx) + c * (tpl.ys - tpl.cy) - oy
    b = np.round(np.mod(tpl.theta + rot, np.pi) / (np.pi / n_bins)).astype(np.int64) % n_bins
    Xi = np.clip(np.round(X0[None, :] + offs_x[:, None]).astype(np.int64), 0, w - 1)
    Yi = np.clip(np.round(Y0[None, :] + offs_y[:, None]).astype(np.int64), 0, h - 1)
    return R[b[None, :], Yi, Xi].mean(1)


def _circle(cx, cy, r, n=200):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return edges.ContourTemplate((cx + r * np.cos(ang)).astype(np.float32), (cy + r * np.sin(ang)).astype(np.float32),
                                 ang.astype(np.float32), float(cx), float(cy))


def _border_only_response(h=120, w=160):
    R = np.zeros((NB, h, w), np.float32)
    R[:, :, 0] = 1.0                                   # the only edge in the "photo" is its left border column
    return R


# ----------------------------------------------------------------------------- _eval semantics
@pytest.mark.parametrize("seed", range(6))
def test_in_frame_outlines_score_bit_identically_to_the_legacy_formula(seed):
    rng = np.random.default_rng(seed)
    h, w = 90, 130
    R = rng.random((NB, h, w)).astype(np.float32)
    tpl = _circle(65, 45, float(rng.integers(8, 25)), n=int(rng.integers(50, 400)))
    tpl.theta = rng.uniform(-np.pi, np.pi, tpl.theta.shape).astype(np.float32)
    g = np.arange(-6, 7)
    GX, GY = np.meshgrid(g, g)
    GX, GY = GX.ravel(), GY.ravel()
    for rot in np.deg2rad([-30, -10, 0, 10, 30]):
        new, cov = edges._eval(R, tpl, 0, 0, GX, GY, rot, with_coverage=True)
        assert np.array_equal(new, _legacy_eval(R, tpl, 0, 0, GX, GY, rot))
        assert np.all(cov == 1.0)


def test_fully_outside_outline_scores_zero_not_the_border_value():
    R = _border_only_response()
    tpl = _circle(-30, 60, 12)                          # entirely left of the image
    z = np.zeros(1, int)
    score, cov = edges._eval(R, tpl, 0, 0, z, z, 0.0, with_coverage=True)
    assert score[0] == 0.0 and cov[0] == 0.0
    assert _legacy_eval(R, tpl, 0, 0, z, z, 0.0)[0] > 0.4      # what the old code reported (artefact)


def test_partially_outside_outline_is_penalised_in_proportion():
    h, w = 100, 100
    R = np.ones((NB, h, w), np.float32)                 # response 1 everywhere inside the frame
    xs = np.linspace(0, 40, 400).astype(np.float32)     # a horizontal line of samples
    tpl = edges.ContourTemplate(xs, np.full(400, 50, np.float32), np.zeros(400, np.float32), 20.0, 50.0)
    for shift, frac_in in [(0, 1.0), (-10, 0.75), (-20, 0.5), (-40, 0.0)]:
        score, cov = edges._eval(R, tpl, 0, 0, np.array([shift]), np.array([0]), 0.0, with_coverage=True)
        # +-0.02: samples are rounded to pixel centres, so the in-frame edge sits at x = -0.5
        assert cov[0] == pytest.approx(frac_in, abs=0.02)
        assert score[0] == pytest.approx(frac_in, abs=0.02)                 # penalised, not 1.0
        assert _legacy_eval(R, tpl, 0, 0, np.array([shift]), np.array([0]), 0.0)[0] == pytest.approx(1.0)


# ----------------------------------------------------------------------------- pose_search
def test_pose_search_does_not_slide_out_of_frame_to_harvest_border_pixels():
    R = _border_only_response()
    field = edges.GradientField(R.max(0), np.zeros(R.shape[1:], np.float32))
    tpl = _circle(22, 60, 18)                           # a washer-like outline close to the left frame edge
    pm = edges.pose_search(field, tpl, radius=30, rotations_deg=(0,), n_bins=NB, selectivity=8, spread=1,
                           min_coverage=0.6)
    assert pm.coverage >= 0.6
    # independent geometric check (rotation 0): how much of the chosen pose's outline is really in the frame?
    h, w = R.shape[1:]
    x, y = tpl.xs + pm.dx, tpl.ys + pm.dy
    in_frame = np.mean((x >= -0.5) & (x < w - 0.5) & (y >= -0.5) & (y < h - 0.5))
    assert in_frame >= 0.6, f"chosen pose keeps only {in_frame:.0%} of the outline in the frame"
    assert pm.score < 0.15
    z = np.zeros(1, int)
    old_pose = _legacy_eval(R, tpl, 0, 0, np.array([-30]), z, 0.0)[0]
    assert old_pose > 0.5                               # i.e. the artefact existed


def test_pose_search_rejects_poses_with_insufficient_coverage():
    R = np.ones((NB, 100, 100), np.float32)
    field = edges.GradientField(R.max(0), np.zeros((100, 100), np.float32))
    tpl = _circle(-2, 50, 20)                           # >40 % of this outline lies outside the frame at every pose
    pm = edges.pose_search(field, tpl, radius=3, rotations_deg=(0,), n_bins=NB, selectivity=8, spread=1,
                           min_coverage=0.9)
    assert pm.score == 0.0 and pm.coverage < 0.9        # not silently a high score: score 0, low coverage reported
    pm2 = edges.pose_search(field, tpl, radius=3, rotations_deg=(0,), n_bins=NB, selectivity=8, spread=1,
                            min_coverage=0.0)
    assert pm2.score > 0.0                              # without the rule the same outline scores


# ----------------------------------------------------------------------------- alignment shares the rule
def test_alignment_scoring_counts_out_of_frame_samples_as_zero():
    from cadinspect.align import _Level, _score_shifts
    R = _border_only_response()
    tpl = _circle(22, 60, 18)
    lv = _Level(R, tpl.xs, tpl.ys, tpl.theta, 22.0, 60.0, 1.0, NB)
    X, Y = tpl.xs.astype(np.float64), tpl.ys.astype(np.float64)
    b = np.zeros(len(X), np.int64)
    s_far = _score_shifts(lv, X, Y, b, np.array([-60]), np.array([0]))
    assert s_far[0] == 0.0                              # fully outside: 0 (legacy clipping gave 1.0)
    s_half = _score_shifts(lv, X, Y, b, np.array([-20]), np.array([0]))
    assert 0.0 <= s_half[0] < 0.1


# ----------------------------------------------------------------------------- detector level
def _edge_scene(left_washer_missing, W=800, H=600):
    """Hardware right at the frame edge (washer rims 5-7 px from the border) plus a frame-edge artefact
    (dark scanner columns on both sides of the photo)."""
    rng = np.random.default_rng(3)
    labels = np.zeros((H, W), np.int32)
    parts, centers, v = [], [(62, 150), (738, 150), (400, 300), (400, 480), (62, 480)], 1
    for i, (cx, cy) in enumerate(centers, 1):
        cv2.circle(labels, (cx, cy), 55, v, -1); parts.append({"name": f"washer_{i}", "value": v}); v += 1
        cv2.fillPoly(labels, [_hexagon(cx, cy, 34, 0)], v); parts.append({"name": f"bolt_{i}", "value": v}); v += 1
    cad = np.zeros((H, W, 3), np.uint8)
    for k in range(1, v):
        cad[labels == k] = (30, 30, 30) if k % 2 == 0 else (90, 90, 90)
    real = cv2.GaussianBlur(rng.integers(150, 230, (H, W, 3)).astype(np.uint8), (0, 0), 3)
    for i, (cx, cy) in enumerate(centers, 1):
        if i == 1 and left_washer_missing:
            continue
        cv2.circle(real, (cx, cy), 55, (185, 185, 180), -1)
        cv2.circle(real, (cx, cy), 55, (90, 90, 90), 2, cv2.LINE_AA)
        hexa = _hexagon(cx, cy, 34, rng.uniform(0, 60))
        cv2.fillPoly(real, [hexa], (215, 215, 212))
        cv2.polylines(real, [hexa], True, (70, 70, 70), 2, cv2.LINE_AA)
    real[:, :2] = 20
    real[:, -2:] = 20                                   # strong vertical edges exactly at the frame border
    real = cv2.GaussianBlur((real.astype(np.float32) + rng.normal(0, 5, real.shape)).clip(0, 255).astype(np.uint8), (0, 0), 1.0)
    return real, cad, labels, parts


@pytest.mark.parametrize("missing", [False, True])
def test_hardware_at_the_frame_edge_is_classified_correctly(missing):
    real, cad, labels, parts = _edge_scene(missing)
    res = inspect(real, cad, labels, parts, Config(work_size=1200))
    status = {p.name: p.status for p in res.parts}
    cov = {p.name: p.contour_coverage for p in res.parts}
    expected_absent = {"washer_1", "bolt_1"} if missing else set()
    assert {n for n, s in status.items() if s == ABSENT} == expected_absent, status
    for n in ("washer_1", "washer_2", "washer_5"):       # the outlines nearest the frame
        assert cov[n] is not None and cov[n] >= 0.9, (n, cov[n])
    if not missing:
        assert all(s == PRESENT for s in status.values())


def test_contour_coverage_is_reported_and_is_one_when_fully_in_frame():
    real, cad, labels, parts = _edge_scene(False)
    res = inspect(real, cad, labels, parts, Config(work_size=1200))
    d = res.parts[0].to_dict()
    assert "contour_coverage" in d
    assert all(p.contour_coverage is not None and 0.0 <= p.contour_coverage <= 1.0 for p in res.parts)
