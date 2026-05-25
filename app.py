from __future__ import annotations

import json
import time
from pathlib import Path

import gradio as gr
from PIL import Image

from src.detector import BackendUnavailableError, DetectorConfig, PatternDetector, detections_to_json
from src.visualization import draw_detections


# Gradio's Code component expects a string, so even validation errors are
# serialized as JSON text. This keeps the UI output type stable for all paths.
def _json_error(message: str) -> str:
    return json.dumps({"error": message}, indent=2)


def _count_message(detections, expected_pattern_count: int | None = None) -> str:
    # In batch mode, zero-count pattern IDs are shown intentionally. It makes
    # missed query patterns visible instead of hiding them in the total count.
    counts: dict[str, int] = {
        f"pattern_{idx}": 0 for idx in range(expected_pattern_count or 0)
    }
    for det in detections:
        counts[det.pattern_id] = counts.get(det.pattern_id, 0) + 1

    total = len(detections)
    if len(counts) <= 1:
        return f"{total} patterns found"

    details = ", ".join(f"{pattern_id}: {count}" for pattern_id, count in sorted(counts.items()))
    return f"{total} patterns found ({details})"


def _build_detector(
    threshold: float,
    max_detections: int,
    max_side: int,
    verifier_enabled: bool,
    verifier_threshold: float,
    template_verifier_enabled: bool,
    template_threshold: float,
    roi_filter_enabled: bool,
) -> PatternDetector:
    # Rebuild per request so sliders are stateless and HuggingFace demos do not
    # leak one user's threshold/image-size settings into another run.
    return PatternDetector(
        DetectorConfig(
            threshold=threshold,
            max_detections=max_detections,
            max_image_side=max_side,
            verifier_enabled=verifier_enabled,
            verifier_final_geometric_threshold=verifier_threshold,
            template_verifier_enabled=template_verifier_enabled,
            template_verifier_threshold=template_threshold,
            roi_filter_enabled=roi_filter_enabled,
        )
    )


def infer_single(
    pattern: Image.Image,
    drawing: Image.Image,
    backend: str,
    threshold: float,
    max_detections: int,
    max_side: int,
    verifier_enabled: bool,
    verifier_threshold: float,
    template_verifier_enabled: bool,
    template_threshold: float,
    roi_filter_enabled: bool,
):
    if pattern is None or drawing is None:
        return None, "", _json_error("Please upload both a pattern image and a drawing image.")

    # Keep app.py thin: the detector owns algorithm decisions, while the UI only
    # adapts user controls and formats outputs for visual review.
    detector = _build_detector(
        threshold,
        max_detections,
        max_side,
        verifier_enabled,
        verifier_threshold,
        template_verifier_enabled,
        template_threshold,
        roi_filter_enabled,
    )
    start = time.perf_counter()
    try:
        detections = detector.detect(pattern, drawing, backend=backend, pattern_id="pattern_0")
    except BackendUnavailableError as exc:
        return None, "", _json_error(str(exc))
    elapsed = time.perf_counter() - start
    annotated = draw_detections(drawing, detections)
    return annotated, _count_message(detections), detections_to_json(detections, elapsed)


def infer_batch(
    pattern_files,
    drawing: Image.Image,
    backend: str,
    threshold: float,
    max_detections: int,
    max_side: int,
    verifier_enabled: bool,
    verifier_threshold: float,
    template_verifier_enabled: bool,
    template_threshold: float,
    roi_filter_enabled: bool,
):
    if not pattern_files or drawing is None:
        return None, "", _json_error("Please upload at least one pattern image and one drawing image.")

    # Batch mode runs each query independently against the same drawing so every
    # uploaded pattern keeps its own pattern_id and can be counted separately.
    patterns = [Image.open(file.name).convert("RGB") for file in pattern_files]
    detector = _build_detector(
        threshold,
        max_detections,
        max_side,
        verifier_enabled,
        verifier_threshold,
        template_verifier_enabled,
        template_threshold,
        roi_filter_enabled,
    )
    start = time.perf_counter()
    try:
        detections = detector.detect_batch(patterns, drawing, backend=backend)
    except BackendUnavailableError as exc:
        return None, "", _json_error(str(exc))
    elapsed = time.perf_counter() - start
    annotated = draw_detections(drawing, detections)
    return annotated, _count_message(detections, expected_pattern_count=len(patterns)), detections_to_json(detections, elapsed)


def _examples():
    root = Path(__file__).parent / "examples"
    drawing = root / "drawing_demo.png"
    return [
        [str(root / "pattern_valve.png"), str(drawing), "resnet", 0.75, 10, 1600, False, 0.55, True, 0.52, True],
        [str(root / "pattern_diamond.png"), str(drawing), "resnet", 0.75, 10, 1600, False, 0.55, True, 0.52, True],
        [str(root / "pattern_bolt.png"), str(drawing), "resnet", 0.75, 10, 1600, False, 0.55, True, 0.52, True],
    ]


with gr.Blocks(title="Zero-Shot Technical Drawing Pattern Detection") as demo:
    gr.Markdown("# Zero-Shot Technical Drawing Pattern Detection")
    gr.Markdown(
        "Upload a query pattern and a BOM/technical drawing. The demo returns bounding boxes, "
        "confidence scores, JSON coordinates, and an annotated image."
    )

    with gr.Tab("Single pattern"):
        with gr.Row():
            pattern = gr.Image(type="pil", label="Pattern image")
            drawing = gr.Image(type="pil", label="Drawing image")
        with gr.Row():
            backend = gr.Dropdown(["resnet", "dinov2"], value="resnet", label="Feature backend")
            threshold = gr.Slider(0.05, 0.95, value=0.75, step=0.01, label="Confidence threshold")
            max_detections = gr.Slider(1, 200, value=10, step=1, label="Max detections")
            max_side = gr.Slider(600, 2400, value=1600, step=100, label="CPU max image side")
        with gr.Row():
            verifier_enabled = gr.Checkbox(value=False, label="Geometric verifier")
            verifier_threshold = gr.Slider(0.05, 0.95, value=0.55, step=0.01, label="Geometry threshold")
        with gr.Row():
            template_verifier_enabled = gr.Checkbox(value=True, label="Template verifier")
            template_threshold = gr.Slider(0.05, 0.95, value=0.52, step=0.01, label="Template threshold")
            roi_filter_enabled = gr.Checkbox(value=True, label="ROI/table filter")
        run = gr.Button("Run inference", variant="primary")
        with gr.Row():
            annotated = gr.Image(type="pil", label="Result visualization")
            with gr.Column():
                result_count = gr.Textbox(label="Result summary", interactive=False)
                result_json = gr.Code(language="json", label="BBox coordinates and confidence scores")

        run.click(
            infer_single,
            inputs=[
                pattern,
                drawing,
                backend,
                threshold,
                max_detections,
                max_side,
                verifier_enabled,
                verifier_threshold,
                template_verifier_enabled,
                template_threshold,
                roi_filter_enabled,
            ],
            outputs=[annotated, result_count, result_json],
        )
        gr.Examples(
            examples=_examples(),
            inputs=[
                pattern,
                drawing,
                backend,
                threshold,
                max_detections,
                max_side,
                verifier_enabled,
                verifier_threshold,
                template_verifier_enabled,
                template_threshold,
                roi_filter_enabled,
            ],
            outputs=[annotated, result_count, result_json],
            fn=infer_single,
            cache_examples=False,
        )

    with gr.Tab("Batch patterns"):
        with gr.Row():
            pattern_files = gr.Files(file_count="multiple", file_types=["image"], label="Pattern images")
            batch_drawing = gr.Image(type="pil", label="Drawing image")
        with gr.Row():
            batch_backend = gr.Dropdown(["resnet", "dinov2"], value="resnet", label="Feature backend")
            batch_threshold = gr.Slider(0.05, 0.95, value=0.75, step=0.01, label="Confidence threshold")
            batch_max_detections = gr.Slider(1, 250, value=20, step=1, label="Max detections")
            batch_max_side = gr.Slider(600, 2400, value=1600, step=100, label="CPU max image side")
        with gr.Row():
            batch_verifier_enabled = gr.Checkbox(value=False, label="Geometric verifier")
            batch_verifier_threshold = gr.Slider(0.05, 0.95, value=0.55, step=0.01, label="Geometry threshold")
        with gr.Row():
            batch_template_verifier_enabled = gr.Checkbox(value=True, label="Template verifier")
            batch_template_threshold = gr.Slider(0.05, 0.95, value=0.52, step=0.01, label="Template threshold")
            batch_roi_filter_enabled = gr.Checkbox(value=True, label="ROI/table filter")
        batch_run = gr.Button("Run batch inference", variant="primary")
        with gr.Row():
            batch_annotated = gr.Image(type="pil", label="Batch result visualization")
            with gr.Column():
                batch_count = gr.Textbox(label="Result summary", interactive=False)
                batch_json = gr.Code(language="json", label="BBox coordinates and confidence scores")

        batch_run.click(
            infer_batch,
            inputs=[
                pattern_files,
                batch_drawing,
                batch_backend,
                batch_threshold,
                batch_max_detections,
                batch_max_side,
                batch_verifier_enabled,
                batch_verifier_threshold,
                batch_template_verifier_enabled,
                batch_template_threshold,
                batch_roi_filter_enabled,
            ],
            outputs=[batch_annotated, batch_count, batch_json],
        )


if __name__ == "__main__":
    demo.launch()
