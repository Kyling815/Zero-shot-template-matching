from __future__ import annotations

from PIL import Image, ImageDraw

from src.detector import Detection
from src.template_verifier import TemplateVerifierConfig, verify_template_candidates


def _make_gate_like_pattern() -> Image.Image:
    image = Image.new("RGB", (64, 64), "white")
    draw = ImageDraw.Draw(image)
    draw.arc((12, 10, 46, 54), start=-65, end=65, fill="black", width=3)
    draw.arc((18, 10, 58, 54), start=105, end=255, fill="black", width=3)
    draw.ellipse((42, 28, 52, 38), outline="black", width=3)
    return image


def _config() -> TemplateVerifierConfig:
    return TemplateVerifierConfig(score_threshold=0.52, roi_filter_enabled=True)


def test_template_verifier_keeps_matching_symbol() -> None:
    pattern = _make_gate_like_pattern()
    drawing = Image.new("RGB", (160, 120), "white")
    drawing.paste(pattern, (50, 30))
    candidate = Detection(x=50, y=30, w=64, h=64, confidence=0.90, scale=1.0, backend="resnet")

    verified = verify_template_candidates(drawing, pattern, [candidate], _config())

    assert len(verified) == 1
    assert verified[0].template_score is not None


def test_template_verifier_rejects_straight_line_fragment() -> None:
    pattern = _make_gate_like_pattern()
    drawing = Image.new("RGB", (160, 120), "white")
    draw = ImageDraw.Draw(drawing)
    draw.line((45, 62, 115, 62), fill="black", width=3)
    candidate = Detection(x=50, y=30, w=64, h=64, confidence=0.92, scale=1.0, backend="resnet")

    verified = verify_template_candidates(drawing, pattern, [candidate], _config())

    assert verified == []


def test_template_verifier_rejects_border_region() -> None:
    pattern = _make_gate_like_pattern()
    drawing = Image.new("RGB", (160, 120), "white")
    draw = ImageDraw.Draw(drawing)
    draw.rectangle((0, 0, 159, 119), outline="black", width=2)
    candidate = Detection(x=0, y=0, w=40, h=40, confidence=0.93, scale=1.0, backend="resnet")

    verified = verify_template_candidates(drawing, pattern, [candidate], _config())

    assert verified == []
