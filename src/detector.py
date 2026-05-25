from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageOps

from .geometric_verifier import GeometricVerifierConfig, verify_candidates
from .template_verifier import TemplateVerifierConfig, verify_template_candidates


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    confidence: float
    scale: float
    backend: str
    pattern_id: str = "pattern_0"
    geometric_score: float | None = None
    chamfer_score: float | None = None
    component_score: float | None = None
    hole_score: float | None = None
    extra_component_penalty: float | None = None
    missing_component_penalty: float | None = None
    final_score: float | None = None
    template_score: float | None = None
    template_coverage: float | None = None
    template_precision: float | None = None
    template_ink_balance: float | None = None
    rejected_reason: str | None = None

    def to_dict(self) -> dict:
        payload = {
            "pattern_id": self.pattern_id,
            "bbox": {
                "x": int(self.x),
                "y": int(self.y),
                "w": int(self.w),
                "h": int(self.h),
            },
            "confidence": round(float(self.confidence), 4),
            "scale": round(float(self.scale), 3),
            "backend": self.backend,
        }
        for key in (
            "geometric_score",
            "chamfer_score",
            "component_score",
            "hole_score",
            "extra_component_penalty",
            "missing_component_penalty",
            "final_score",
            "template_score",
            "template_coverage",
            "template_precision",
            "template_ink_balance",
        ):
            value = getattr(self, key)
            if value is not None:
                payload[key] = round(float(value), 4)
        if self.rejected_reason:
            payload["rejected_reason"] = self.rejected_reason
        return payload


@dataclass
class DetectorConfig:
    # Deep feature scores are normalized per heatmap, so the public threshold is
    # a relative confidence cutoff rather than a calibrated probability.
    threshold: float = 0.75
    max_detections: int = 20
    nms_iou: float = 0.32
    max_image_side: int = 1800
    scales: tuple[float, ...] = (0.70, 0.85, 0.90, 1.00, 1.10, 1.15, 1.20, 1.30)
    top_candidates_per_scale: int = 160
    # Disabled by default because real detector boxes can be approximate and
    # schematic crops often include wires/text. Keep the stage available for
    # later tuning without letting it suppress all detections today.
    verifier_enabled: bool = False
    verifier_normalized_size: int = 128
    verifier_final_geometric_threshold: float = 0.55
    verifier_chamfer_threshold: float = 0.45
    verifier_component_threshold: float = 0.25
    verifier_min_component_area_ratio: float = 0.0008
    verifier_max_noise_area: int = 4
    verifier_max_extra_component_penalty: float = 0.18
    verifier_max_missing_component_penalty: float = 0.18
    verifier_debug_visualization: bool = False
    verifier_debug_output_dir: str | None = None
    lightweight_shape_filter_enabled: bool = True
    lightweight_shape_threshold: float = 0.42
    template_verifier_enabled: bool = True
    template_verifier_threshold: float = 0.52
    template_verifier_min_coverage: float = 0.48
    template_verifier_min_precision: float = 0.28
    roi_filter_enabled: bool = True
    roi_border_margin_ratio: float = 0.035
    roi_ruled_region_threshold: float = 0.055

    def geometric_config(self) -> GeometricVerifierConfig:
        return GeometricVerifierConfig(
            verifier_enabled=self.verifier_enabled,
            normalized_size=self.verifier_normalized_size,
            final_geometric_threshold=self.verifier_final_geometric_threshold,
            chamfer_threshold=self.verifier_chamfer_threshold,
            component_threshold=self.verifier_component_threshold,
            min_component_area_ratio=self.verifier_min_component_area_ratio,
            max_noise_area=self.verifier_max_noise_area,
            max_extra_component_penalty=self.verifier_max_extra_component_penalty,
            max_missing_component_penalty=self.verifier_max_missing_component_penalty,
            debug_visualization=self.verifier_debug_visualization,
            debug_output_dir=self.verifier_debug_output_dir,
        )

    def template_config(self) -> TemplateVerifierConfig:
        return TemplateVerifierConfig(
            enabled=self.template_verifier_enabled,
            score_threshold=self.template_verifier_threshold,
            min_coverage=self.template_verifier_min_coverage,
            min_precision=self.template_verifier_min_precision,
            roi_filter_enabled=self.roi_filter_enabled,
            border_margin_ratio=self.roi_border_margin_ratio,
            ruled_region_threshold=self.roi_ruled_region_threshold,
        )


class BackendUnavailableError(RuntimeError):
    """Raised when an explicitly requested feature backend cannot be loaded."""


class PatternDetector:
    """Zero-shot feature-similarity detector.

    The public backend names follow the assessment plan:
    - ``resnet`` uses dense ImageNet ResNet18 features.
    - ``dinov2`` uses DINOv2 ViT-S/14 patch-token features.
    """

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self.last_backend_error: str | None = None

    def detect(
        self,
        pattern: Image.Image | str | Path | np.ndarray,
        drawing: Image.Image | str | Path | np.ndarray,
        backend: str = "resnet",
        pattern_id: str = "pattern_0",
    ) -> list[Detection]:
        pattern_img = _load_image(pattern)
        drawing_img = _load_image(drawing)

        pattern_gray = _to_gray_float(pattern_img)
        drawing_gray = _to_gray_float(drawing_img)
        # Cropping the query removes blank margins from uploaded screenshots.
        # Without this, correlation spends too much capacity matching whitespace.
        pattern_crop = _crop_foreground(pattern_gray)
        # Large drawings are resized for latency, then detections are mapped
        # back to original coordinates through resize_ratio.
        drawing_work, resize_ratio = _resize_max_side(drawing_gray, self.config.max_image_side)

        selected_backend = _resolve_backend(backend)
        deep_results = self._try_deep_backend(
            pattern_crop, drawing_work, drawing_gray, selected_backend, resize_ratio, pattern_id
        )
        if deep_results is None:
            detail = f" {self.last_backend_error}" if self.last_backend_error else ""
            raise BackendUnavailableError(
                f"The '{selected_backend}' backend is unavailable.{detail} "
                "Install torch/torchvision and make sure model weights are available."
            )
        return deep_results

    def detect_batch(
        self,
        patterns: Sequence[Image.Image | str | Path | np.ndarray],
        drawing: Image.Image | str | Path | np.ndarray,
        backend: str = "resnet",
    ) -> list[Detection]:
        all_detections: list[Detection] = []
        for idx, pattern in enumerate(patterns):
            all_detections.extend(
                self.detect(pattern, drawing, backend=backend, pattern_id=f"pattern_{idx}")
            )
        return all_detections

    def _try_deep_backend(
        self,
        pattern_crop: np.ndarray,
        drawing_work: np.ndarray,
        drawing_gray: np.ndarray,
        backend: str,
        resize_ratio: float,
        pattern_id: str,
    ) -> list[Detection] | None:
        try:
            from .deep_features import deep_similarity_heatmaps

            self.last_backend_error = None
            heatmaps = deep_similarity_heatmaps(
                pattern_crop=pattern_crop,
                drawing=drawing_work,
                backend=backend,
                scales=self.config.scales,
            )
        except Exception as exc:
            self.last_backend_error = f"{backend}: {exc}"
            return None

        candidates: list[Detection] = []
        for item in heatmaps:
            # CNN/ViT cosine responses are not calibrated across images or
            # scales. Normalize each heatmap before local-max thresholding so a
            # usable threshold range works for both ResNet and DINOv2.
            heatmap = _normalize_heatmap(item["heatmap"])
            q_h = int(item["height"])
            q_w = int(item["width"])
            scale = float(item["scale"])
            candidates.extend(
                _detections_from_heatmap(
                    heatmap=heatmap,
                    q_w=q_w,
                    q_h=q_h,
                    scale=scale,
                    resize_ratio=resize_ratio,
                    backend=backend,
                    pattern_id=pattern_id,
                    # Use a looser proposal threshold than the final threshold.
                    # Technical symbols can be weakened by attached wires, so
                    # post-NMS geometric verification gets plausible locations.
                    threshold=max(0.35, self.config.threshold - 0.30),
                    limit=self.config.top_candidates_per_scale,
                    stride_x=float(item.get("stride_x", item.get("stride", 1.0))),
                    stride_y=float(item.get("stride_y", item.get("stride", 1.0))),
                )
            )

        # Deep features propose visually similar regions; NMS first removes
        # duplicate boxes, then geometric verification rejects symbols with
        # missing or extra foreground structure such as XOR/XNOR output bubbles.
        nms_limit = max(self.config.max_detections * 4, self.config.max_detections)
        proposals = _nms(candidates, self.config.nms_iou, nms_limit)
        # Geometric verification is currently an optional no-op unless
        # explicitly enabled. The module is kept for future tuning, but the
        # default pipeline returns the feature + NMS detections.
        verified = verify_candidates(
            drawing_image=drawing_gray,
            query_pattern_image=pattern_crop,
            candidate_boxes=proposals,
            config=self.config.geometric_config(),
        )
        if not self.config.verifier_enabled:
            verified = [det for det in verified if det.confidence >= self.config.threshold]
            if self.config.template_verifier_enabled:
                verified = verify_template_candidates(
                    drawing_image=drawing_gray,
                    query_pattern_image=pattern_crop,
                    candidate_boxes=verified,
                    config=self.config.template_config(),
                )
            elif self.config.lightweight_shape_filter_enabled:
                verified = _lightweight_shape_filter(
                    detections=verified,
                    pattern_crop=pattern_crop,
                    drawing_gray=drawing_gray,
                    threshold=self.config.lightweight_shape_threshold,
                )
        verified = sorted(
            verified,
            key=lambda det: (
                float(det.final_score) if det.final_score is not None else float(det.confidence),
                float(det.confidence),
            ),
            reverse=True,
        )
        return verified[: self.config.max_detections]


def detections_to_json(detections: Iterable[Detection], inference_time_s: float | None = None) -> str:
    payload = {
        "detections": [det.to_dict() for det in detections],
    }
    if inference_time_s is not None:
        payload["inference_time_s"] = round(float(inference_time_s), 3)
    return json.dumps(payload, indent=2)


def _load_image(image: Image.Image | str | Path | np.ndarray) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        array = image
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        return Image.fromarray(array).convert("RGB")
    return Image.open(image).convert("RGB")


def _to_gray_float(image: Image.Image) -> np.ndarray:
    # Grayscale + autocontrast reduce scan/color variation while preserving the
    # line geometry that matters for schematic symbols.
    gray = ImageOps.grayscale(image)
    gray = ImageOps.autocontrast(gray)
    return np.asarray(gray, dtype=np.float32) / 255.0


def _crop_foreground(gray: np.ndarray, pad: int = 6) -> np.ndarray:
    # Percentile-based ink detection is more robust than a fixed threshold for
    # screenshots, scanned drawings, and antialiased exports.
    ink = 1.0 - gray
    threshold = max(0.08, float(np.percentile(ink, 92)) * 0.35)
    ys, xs = np.where(ink > threshold)
    if len(xs) == 0 or len(ys) == 0:
        return gray
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + pad + 1, gray.shape[0])
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, gray.shape[1])
    return gray[y0:y1, x0:x1]


def _resize_max_side(gray: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    # A max-side guard keeps HuggingFace CPU demos responsive; returning the
    # ratio keeps final bbox coordinates in the user's original image space.
    h, w = gray.shape
    side = max(h, w)
    if side <= max_side:
        return gray, 1.0
    ratio = max_side / float(side)
    resized = _resize_array(gray, ratio)
    return resized, ratio


def _resize_array(gray: np.ndarray, scale: float) -> np.ndarray:
    h, w = gray.shape
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    image = Image.fromarray(np.clip(gray * 255.0, 0, 255).astype(np.uint8), mode="L")
    resized = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Map deep-feature responses to a robust 0..1 confidence range."""
    heatmap = np.nan_to_num(heatmap.astype(np.float32), nan=-1.0, posinf=-1.0, neginf=-1.0)
    if heatmap.size == 0:
        return heatmap

    low = float(np.percentile(heatmap, 50))
    high = float(heatmap.max())
    if high <= low + 1e-6:
        return np.zeros_like(heatmap, dtype=np.float32)

    normalized = (heatmap - low) / (high - low)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def _lightweight_shape_filter(
    detections: list[Detection],
    pattern_crop: np.ndarray,
    drawing_gray: np.ndarray,
    threshold: float,
) -> list[Detection]:
    if not detections:
        return []

    query_mask = _binary_ink_mask(pattern_crop)
    filtered: list[Detection] = []
    for det in detections:
        best_score = -1.0
        jitter = max(2, int(round(min(det.w, det.h) * 0.10)))
        offsets = sorted({-jitter, -(jitter // 2), 0, jitter // 2, jitter})
        for dy in offsets:
            for dx in offsets:
                x = min(max(0, det.x + dx), max(0, drawing_gray.shape[1] - det.w))
                y = min(max(0, det.y + dy), max(0, drawing_gray.shape[0] - det.h))
                crop = drawing_gray[y : y + det.h, x : x + det.w]
                if crop.shape[0] < 4 or crop.shape[1] < 4:
                    continue
                crop_resized = _resize_to(crop, query_mask.shape[1], query_mask.shape[0])
                score = _mask_similarity(query_mask, _binary_ink_mask(crop_resized))
                best_score = max(best_score, score)

        if best_score >= threshold:
            det.geometric_score = float(best_score)
            det.final_score = float(best_score)
            filtered.append(det)
    return filtered


def _binary_ink_mask(gray: np.ndarray) -> np.ndarray:
    ink = 1.0 - gray.astype(np.float32)
    cutoff = max(0.08, float(np.percentile(ink, 80)) * 0.45)
    return ink > cutoff


def _mask_similarity(query_mask: np.ndarray, candidate_mask: np.ndarray) -> float:
    query_count = int(query_mask.sum())
    candidate_count = int(candidate_mask.sum())
    if query_count == 0 or candidate_count == 0:
        return 0.0

    candidate_dilated = _dilate_mask(candidate_mask, radius=2)
    query_dilated = _dilate_mask(query_mask, radius=2)
    query_coverage = float(np.logical_and(query_mask, candidate_dilated).sum()) / float(query_count)
    candidate_precision = float(np.logical_and(candidate_mask, query_dilated).sum()) / float(candidate_count)
    ink_ratio = candidate_count / float(query_count)
    ink_balance = min(ink_ratio, 1.0 / max(ink_ratio, 1e-6))

    # Coverage keeps true symbols with slight line shifts; precision and ink
    # balance suppress borders, table lines, and other partial straight strokes.
    return 0.45 * query_coverage + 0.40 * candidate_precision + 0.15 * ink_balance


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    padded = np.pad(mask, ((radius, radius), (radius, radius)), mode="constant")
    output = np.zeros_like(mask, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            output |= padded[
                radius + dy : radius + dy + mask.shape[0],
                radius + dx : radius + dx + mask.shape[1],
            ]
    return output


def _resize_to(gray: np.ndarray, width: int, height: int) -> np.ndarray:
    image = Image.fromarray(np.clip(gray * 255.0, 0, 255).astype(np.uint8), mode="L")
    resized = image.resize((max(1, width), max(1, height)), Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _detections_from_heatmap(
    heatmap: np.ndarray,
    q_w: int,
    q_h: int,
    scale: float,
    resize_ratio: float,
    backend: str,
    pattern_id: str,
    threshold: float,
    limit: int,
    stride_x: float,
    stride_y: float,
) -> list[Detection]:
    if heatmap.size == 0:
        return []

    # Local maxima avoid returning dense clusters around the same symbol before
    # NMS performs the larger-scale duplicate cleanup.
    mask = heatmap >= threshold
    maxima = _local_maxima(mask, heatmap)
    ys, xs = np.where(maxima)
    if len(xs) == 0:
        return []

    scores = heatmap[ys, xs]
    if len(scores) > limit:
        keep = np.argpartition(scores, -limit)[-limit:]
        xs, ys, scores = xs[keep], ys[keep], scores[keep]

    order = np.argsort(-scores)
    detections: list[Detection] = []
    inv_ratio = 1.0 / resize_ratio
    for idx in order:
        x = int(round(xs[idx] * stride_x * inv_ratio))
        y = int(round(ys[idx] * stride_y * inv_ratio))
        w = int(round(q_w * inv_ratio))
        h = int(round(q_h * inv_ratio))
        detections.append(
            Detection(
                x=max(0, x),
                y=max(0, y),
                w=max(1, w),
                h=max(1, h),
                confidence=float(scores[idx]),
                scale=scale,
                backend=backend,
                pattern_id=pattern_id,
            )
        )
    return detections


def _local_maxima(mask: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    padded = np.pad(heatmap, ((1, 1), (1, 1)), mode="edge")
    maxima = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            neighbor = padded[1 + dy : 1 + dy + heatmap.shape[0], 1 + dx : 1 + dx + heatmap.shape[1]]
            maxima &= heatmap >= neighbor
    return maxima


def _nms(detections: list[Detection], iou_threshold: float, max_detections: int) -> list[Detection]:
    # NMS is applied after all scales so the detector keeps the strongest box
    # for each physical symbol instead of one box per scale.
    if not detections:
        return []
    detections = sorted(detections, key=lambda det: det.confidence, reverse=True)
    kept: list[Detection] = []
    for det in detections:
        if all(_iou(det, chosen) <= iou_threshold for chosen in kept):
            kept.append(det)
            if len(kept) >= max_detections:
                break
    return kept


def _iou(a: Detection, b: Detection) -> float:
    ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
    bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h
    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    union = a.w * a.h + b.w * b.h - inter
    return 0.0 if union <= 0 else inter / float(union)


def _resolve_backend(backend: str) -> str:
    value = (backend or "resnet").strip().lower()
    if value not in {"resnet", "dinov2"}:
        raise ValueError("Feature backend must be either 'resnet' or 'dinov2'.")
    return value
