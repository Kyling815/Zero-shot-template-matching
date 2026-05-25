from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image

from src.detector import BackendUnavailableError, DetectorConfig, PatternDetector, detections_to_json
from src.visualization import draw_detections


def count_message(detections, expected_pattern_count: int | None = None) -> str:
    # The CLI mirrors the app summary, including zero-count batch patterns, so
    # automated runs can quickly reveal when one query image was missed.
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


def parse_args() -> argparse.Namespace:
    # Expose only the assignment-required deep backends. Threshold and image-size
    # controls stay configurable because technical drawings vary widely in scan
    # quality and symbol scale.
    parser = argparse.ArgumentParser(description="Zero-shot pattern detection in technical drawings.")
    parser.add_argument("--pattern", nargs="+", required=True, help="One or more pattern image paths.")
    parser.add_argument("--drawing", required=True, help="Drawing image path.")
    parser.add_argument("--output", default="outputs/result.png", help="Annotated output image path.")
    parser.add_argument("--json", default="outputs/result.json", help="JSON result path.")
    parser.add_argument("--backend", default="resnet", choices=["resnet", "dinov2"])
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--max-detections", type=int, default=20)
    parser.add_argument("--max-image-side", type=int, default=1800)
    parser.add_argument("--enable-verifier", action="store_true", help="Run optional second-stage geometric verification.")
    parser.add_argument("--disable-verifier", action="store_true", help="Deprecated no-op; verifier is disabled by default.")
    parser.add_argument("--geometry-threshold", type=float, default=0.55, help="Minimum geometric score for verified boxes.")
    parser.add_argument("--disable-template-verifier", action="store_true", help="Skip default binary template verification.")
    parser.add_argument("--template-threshold", type=float, default=0.52, help="Minimum binary template score.")
    parser.add_argument("--disable-roi-filter", action="store_true", help="Search borders/tables/title blocks too.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = PatternDetector(
        DetectorConfig(
            threshold=args.threshold,
            max_detections=args.max_detections,
            max_image_side=args.max_image_side,
            verifier_enabled=args.enable_verifier and not args.disable_verifier,
            verifier_final_geometric_threshold=args.geometry_threshold,
            template_verifier_enabled=not args.disable_template_verifier,
            template_verifier_threshold=args.template_threshold,
            roi_filter_enabled=not args.disable_roi_filter,
        )
    )

    drawing = Image.open(args.drawing).convert("RGB")
    start = time.perf_counter()
    try:
        # Batch inference is used for both one and many patterns so the output
        # format is identical across CLI workflows.
        detections = detector.detect_batch(args.pattern, drawing, backend=args.backend)
    except BackendUnavailableError as exc:
        raise SystemExit(f"Backend error: {exc}") from exc
    inference_time = time.perf_counter() - start

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    draw_detections(drawing, detections).save(output_path)

    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(detections_to_json(detections, inference_time), encoding="utf-8")

    print(count_message(detections, expected_pattern_count=len(args.pattern)))
    print(f"Inference time: {inference_time:.2f}s")
    print(f"Annotated image: {output_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
