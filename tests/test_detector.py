from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw

from src.detector import (
    Detection,
    DetectorConfig,
    PatternDetector,
    _crop_foreground,
    _lightweight_shape_filter,
    _to_gray_float,
    detections_to_json,
)


def _make_pattern() -> Image.Image:
    image = Image.new("RGB", (64, 64), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((18, 16, 46, 44), outline="black", width=2)
    draw.line((18, 16, 46, 44), fill="black", width=2)
    draw.line((46, 16, 18, 44), fill="black", width=2)
    return image


def _make_drawing(pattern: Image.Image) -> Image.Image:
    drawing = Image.new("RGB", (180, 130), "white")
    drawing.paste(pattern, (72, 38))
    return drawing


def test_detections_to_json_contains_expected_bbox_shape() -> None:
    # JSON output is part of the assessment contract, so this test locks the
    # bbox shape and score rounding separately from the visual renderer.
    payload = json.loads(
        detections_to_json(
            [
                Detection(
                    x=3,
                    y=4,
                    w=10,
                    h=11,
                    confidence=0.98765,
                    scale=1.0,
                    backend="resnet",
                    pattern_id="pattern_0",
                )
            ],
            inference_time_s=1.23456,
        )
    )

    assert payload["detections"][0]["bbox"] == {"x": 3, "y": 4, "w": 10, "h": 11}
    assert payload["detections"][0]["confidence"] == 0.9877
    assert payload["inference_time_s"] == 1.235


def test_resnet_backend_consumes_deep_similarity_heatmaps(monkeypatch) -> None:
    pattern = _make_pattern()
    drawing = _make_drawing(pattern)

    def fake_heatmaps(pattern_crop, drawing, backend, scales):
        # Mock the deep backend so the detector post-processing can be tested
        # without downloading model weights in CI or on a reviewer machine.
        heatmap = np.zeros((90, 120), dtype=np.float32)
        heatmap[48, 84] = 0.92
        return [
            {
                "heatmap": heatmap,
                "width": 41,
                "height": 41,
                "scale": 1.0,
                "stride_x": 1.0,
                "stride_y": 1.0,
            }
        ]

    monkeypatch.setattr("src.deep_features.deep_similarity_heatmaps", fake_heatmaps)
    detector = PatternDetector(
        DetectorConfig(
            threshold=0.75,
            max_detections=5,
            max_image_side=400,
            scales=(1.0,),
            top_candidates_per_scale=20,
        )
    )

    detections = detector.detect(pattern, drawing, backend="resnet")

    assert detections
    best = detections[0]
    assert best.backend == "resnet"
    assert best.x == 84
    assert best.y == 48
    assert best.w == 41
    assert best.h == 41
    assert best.confidence >= 0.75


def test_disabled_verifier_still_respects_public_threshold(monkeypatch) -> None:
    pattern = _make_pattern()
    drawing = _make_drawing(pattern)

    def fake_heatmaps(pattern_crop, drawing, backend, scales):
        heatmap = np.zeros((90, 120), dtype=np.float32)
        heatmap[20, 20] = 0.62
        heatmap[48, 84] = 0.86
        return [
            {
                "heatmap": heatmap,
                "width": 41,
                "height": 41,
                "scale": 1.0,
                "stride_x": 1.0,
                "stride_y": 1.0,
            }
        ]

    monkeypatch.setattr("src.deep_features.deep_similarity_heatmaps", fake_heatmaps)
    detector = PatternDetector(
        DetectorConfig(
            threshold=0.75,
            max_detections=5,
            max_image_side=400,
            scales=(1.0,),
            top_candidates_per_scale=20,
            verifier_enabled=False,
        )
    )

    detections = detector.detect(pattern, drawing, backend="resnet")

    assert detections
    assert all(det.confidence >= 0.75 for det in detections)


def test_lightweight_shape_filter_rejects_straight_line_fragment() -> None:
    pattern = _make_pattern()
    drawing = Image.new("RGB", (120, 90), "white")
    draw = ImageDraw.Draw(drawing)
    draw.line((25, 30, 80, 30), fill="black", width=2)

    detections = [
        Detection(x=25, y=10, w=41, h=41, confidence=0.90, scale=1.0, backend="resnet")
    ]

    filtered = _lightweight_shape_filter(
        detections=detections,
        pattern_crop=_crop_foreground(_to_gray_float(pattern)),
        drawing_gray=_to_gray_float(drawing),
        threshold=0.42,
    )

    assert filtered == []
