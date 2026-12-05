"""Synthetic CAD/photo scenes shared by the test modules (no files, deterministic per seed)."""
import cv2
import numpy as np


def _hexagon(cx, cy, r, rot):
    a = np.deg2rad(rot) + np.arange(6) * np.pi / 3
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1).astype(np.int32)


def make_scene(seed=0, W=1200, H=900):
    rng = np.random.default_rng(seed)
    labels = np.zeros((H, W), np.int32)
    parts = [{"Name": "plate", "StencilValue": 1}]
    cv2.rectangle(labels, (200, 150), (1000, 750), 1, -1)
    centers = [(330, 280), (870, 280), (600, 450), (330, 620), (870, 620)]
    v = 2
    for i, (cx, cy) in enumerate(centers, 1):
        cv2.circle(labels, (cx, cy), 62, v, -1); parts.append({"Name": f"washer_{i}", "StencilValue": v}); v += 1
        cv2.fillPoly(labels, [_hexagon(cx, cy, 40, 0)], v); parts.append({"Name": f"bolt_{i}", "StencilValue": v}); v += 1
    parts.append({"Name": "hidden_nut", "StencilValue": 99})         # not in the mask at all

    # CAD render: flat dark-blue shading
    cad = np.zeros((H, W, 3), np.uint8)
    cad[labels == 1] = (110, 80, 40)
    for k in range(2, v):
        cad[labels == k] = (30, 30, 30) if k % 2 == 0 else (90, 90, 90)

    # Photo: grey plate on textured background, silver hardware, random bolt rotation
    real = rng.integers(150, 230, (H, W, 3)).astype(np.uint8)
    real = cv2.GaussianBlur(real, (0, 0), 3)
    cv2.rectangle(real, (200, 150), (1000, 750), (128, 128, 125), -1)
    missing_pair, empty_hole = 2, 5          # washer_2+bolt_2 removed, bolt_5 missing
    for i, (cx, cy) in enumerate(centers, 1):
        if i == missing_pair:
            continue
        cv2.circle(real, (cx, cy), 62, (185, 185, 180), -1)
        cv2.circle(real, (cx, cy), 62, (90, 90, 90), 2, cv2.LINE_AA)
        if i == empty_hole:
            cv2.circle(real, (cx, cy), 18, (40, 40, 40), -1)
            continue
        hexa = _hexagon(cx, cy, 40, rng.uniform(0, 60))
        cv2.fillPoly(real, [hexa], (215, 215, 212))
        cv2.polylines(real, [hexa], True, (70, 70, 70), 2, cv2.LINE_AA)
    real = real.astype(np.float32) + rng.normal(0, 6, real.shape)
    M = np.float32([[1, 0, 7], [0, 1, -5]])                          # residual misregistration
    real = cv2.warpAffine(np.clip(real, 0, 255).astype(np.uint8), M, (W, H), borderMode=cv2.BORDER_REFLECT)
    real = cv2.GaussianBlur(real, (0, 0), 1.0)
    expected_absent = {"washer_2", "bolt_2", "bolt_5"}
    return real, cad, labels, parts, expected_absent



def transform(img, angle_deg=0.0, tx=0.0, ty=0.0, scale=1.0):
    """Global similarity transform about the image centre (angle: counter-clockwise positive,
    the cv2.getRotationMatrix2D convention), then translation. Border is reflected."""
    H, W = img.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle_deg, scale)
    M[:, 2] += [tx, ty]
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def write_sample_files(folder, seed=0, real_name="BG_00.png", real=None):
    """Write a synthetic scene to disk in the sample-folder layout (FG_/Mask_/json/BG_).

    Returns the set of part names that are truly absent in the photo."""
    import json
    real0, cad, labels, parts, expected = make_scene(seed)
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "FG_00.png"), cad)
    m = np.zeros(labels.shape + (3,), np.uint8)
    m[..., 2] = labels.astype(np.uint8)                       # stencil value in the red channel (BGR)
    cv2.imwrite(str(folder / "Mask_00_00.bmp"), m)
    (folder / "0000.json").write_text(json.dumps({"Mask_00_00.bmp": [
        {"NodeId": i, "Name": p["Name"], "StencilValue": p["StencilValue"]} for i, p in enumerate(parts)]}))
    cv2.imwrite(str(folder / real_name), real0 if real is None else real)
    return expected
