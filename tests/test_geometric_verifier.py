from __future__ import annotations

from PIL import Image, ImageDraw

from src.detector import Detection
from src.geometric_verifier import GeometricVerifierConfig, score_geometry, verify_candidates


def _xor_gate(size: int = 128, bubble: bool = False, stroke: int = 4, offset: tuple[int, int] = (0, 0)) -> Image.Image:
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    ox, oy = offset
    scale = size / 128.0

    def p(x: int, y: int) -> tuple[int, int]:
        return int(round(x * scale + ox)), int(round(y * scale + oy))

    w = max(1, int(round(stroke * scale)))
    draw.arc((p(16, 22), p(74, 106)), start=-65, end=65, fill="black", width=w)
    draw.arc((p(4, 22), p(62, 106)), start=-65, end=65, fill="black", width=w)
    draw.arc((p(24, 22), p(118, 106)), start=105, end=255, fill="black", width=w)
    draw.line((p(90, 64), p(118, 64)), fill="black", width=w)
    if bubble:
        draw.ellipse((p(110, 56), p(124, 70)), outline="black", width=w)
    return image


def _or_gate(size: int = 128) -> Image.Image:
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    draw.arc((16, 22, 74, 106), start=-65, end=65, fill="black", width=4)
    draw.arc((24, 22, 118, 106), start=105, end=255, fill="black", width=4)
    draw.line((90, 64, 118, 64), fill="black", width=4)
    return image


def _config() -> GeometricVerifierConfig:
    return GeometricVerifierConfig(
        normalized_size=128,
        final_geometric_threshold=0.55,
        chamfer_threshold=0.42,
        component_threshold=0.20,
    )


def test_identical_pattern_receives_high_geometric_score() -> None:
    pattern = _xor_gate()

    score = score_geometry(pattern, pattern, _config())

    assert score["accepted"] is True
    assert score["final_score"] >= 0.90
    assert score["chamfer_score"] >= 0.95


def test_extra_bubble_is_penalized_when_query_has_no_bubble() -> None:
    query = _xor_gate(bubble=False)
    candidate = _xor_gate(bubble=True)

    score = score_geometry(query, candidate, _config())

    assert score["accepted"] is False
    assert score["final_score"] < 0.55


def test_missing_bubble_is_penalized_when_query_has_bubble() -> None:
    query = _xor_gate(bubble=True)
    candidate = _xor_gate(bubble=False)

    score = score_geometry(query, candidate, _config())

    assert score["accepted"] is False
    assert score["final_score"] < 0.55


def test_slight_translation_scaling_and_stroke_change_still_passes() -> None:
    query = _xor_gate(size=128, stroke=4)
    candidate = _xor_gate(size=116, stroke=5, offset=(4, -2))

    score = score_geometry(query, candidate, _config())

    assert score["accepted"] is True
    assert score["final_score"] >= 0.60


def test_different_symbol_is_rejected() -> None:
    query = _xor_gate()
    candidate = _or_gate()

    score = score_geometry(query, candidate, _config())

    assert score["accepted"] is False
    assert score["final_score"] < 0.55


def test_verify_candidates_preserves_box_and_feature_score() -> None:
    pattern = _xor_gate(bubble=False)
    drawing = Image.new("RGB", (180, 140), "white")
    drawing.paste(_xor_gate(bubble=False), (20, 6))
    candidate = Detection(x=20, y=6, w=128, h=128, confidence=0.91, scale=1.0, backend="resnet")

    verified = verify_candidates(drawing, pattern, [candidate], _config())

    assert len(verified) == 1
    assert verified[0].x == 20
    assert verified[0].y == 6
    assert verified[0].confidence == 0.91
    assert verified[0].geometric_score is not None
