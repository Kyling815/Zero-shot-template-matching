from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps


@dataclass
class TemplateVerifierConfig:
    enabled: bool = True
    score_threshold: float = 0.52
    scales: tuple[float, ...] = (0.90, 1.00, 1.10)
    shift_ratio: float = 0.12
    dilation_radius: int = 2
    min_coverage: float = 0.48
    min_precision: float = 0.28
    roi_filter_enabled: bool = True
    border_margin_ratio: float = 0.035
    ruled_region_threshold: float = 0.055


def verify_template_candidates(
    drawing_image: Image.Image | np.ndarray,
    query_pattern_image: Image.Image | np.ndarray,
    candidate_boxes: Iterable[Any],
    config: TemplateVerifierConfig | dict | None = None,
) -> list[Any]:
    cfg = _coerce_config(config)
    candidates = list(candidate_boxes)
    if not cfg.enabled:
        return candidates

    drawing_gray = _to_gray_float(drawing_image)
    query_mask = _foreground_mask(_to_gray_float(query_pattern_image))
    verified: list[Any] = []

    for candidate in candidates:
        box = _box_from_candidate(candidate)
        if box is None:
            continue
        if cfg.roi_filter_enabled and _is_non_symbol_region(drawing_gray, box, cfg):
            _set_metric(candidate, "rejected_reason", "non_symbol_region")
            continue

        metrics = score_template_match(drawing_gray, query_mask, box, cfg)
        if metrics["accepted"]:
            for key, value in metrics.items():
                if key != "accepted":
                    _set_metric(candidate, key, value)
            verified.append(candidate)
        else:
            _set_metric(candidate, "rejected_reason", metrics["rejected_reason"])

    return verified


def score_template_match(
    drawing_gray: np.ndarray,
    query_mask: np.ndarray,
    box: tuple[int, int, int, int],
    config: TemplateVerifierConfig | dict | None = None,
) -> dict[str, float | str | bool]:
    cfg = _coerce_config(config)
    x, y, w, h = box
    cx = x + w / 2.0
    cy = y + h / 2.0
    shift = max(1, int(round(min(w, h) * cfg.shift_ratio)))
    offsets = sorted({-shift, -(shift // 2), 0, shift // 2, shift})

    best = {
        "template_score": 0.0,
        "template_coverage": 0.0,
        "template_precision": 0.0,
        "template_ink_balance": 0.0,
    }
    for scale in cfg.scales:
        sw = max(4, int(round(w * scale)))
        sh = max(4, int(round(h * scale)))
        resized_query = _resize_mask(query_mask, sw, sh)
        for dy in offsets:
            for dx in offsets:
                sx = int(round(cx - sw / 2.0 + dx))
                sy = int(round(cy - sh / 2.0 + dy))
                crop = _crop_gray(drawing_gray, sx, sy, sw, sh)
                if crop.shape != resized_query.shape:
                    continue
                candidate_mask = _foreground_mask(crop)
                score, coverage, precision, ink_balance = _mask_match_score(
                    resized_query,
                    candidate_mask,
                    cfg.dilation_radius,
                )
                if score > best["template_score"]:
                    best = {
                        "template_score": float(score),
                        "template_coverage": float(coverage),
                        "template_precision": float(precision),
                        "template_ink_balance": float(ink_balance),
                    }

    accepted = (
        best["template_score"] >= cfg.score_threshold
        and best["template_coverage"] >= cfg.min_coverage
        and best["template_precision"] >= cfg.min_precision
    )
    reason = ""
    if not accepted:
        if best["template_coverage"] < cfg.min_coverage:
            reason = "template_missing_query_strokes"
        elif best["template_precision"] < cfg.min_precision:
            reason = "template_extra_candidate_strokes"
        else:
            reason = "template_score_below_threshold"

    return {
        **best,
        "accepted": accepted,
        "rejected_reason": reason,
    }


def _coerce_config(config: TemplateVerifierConfig | dict | None) -> TemplateVerifierConfig:
    if isinstance(config, TemplateVerifierConfig):
        return config
    if isinstance(config, dict):
        return TemplateVerifierConfig(**config)
    return TemplateVerifierConfig()


def _to_gray_float(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        gray = ImageOps.grayscale(image)
        gray = ImageOps.autocontrast(gray)
        return np.asarray(gray, dtype=np.float32) / 255.0
    array = np.asarray(image)
    if array.ndim == 3:
        array = array[..., :3].astype(np.float32)
        array = 0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2]
    array = array.astype(np.float32)
    if array.size and float(array.max()) > 1.5:
        array = array / 255.0
    return np.clip(array, 0.0, 1.0)


def _foreground_mask(gray: np.ndarray) -> np.ndarray:
    ink = 1.0 - gray.astype(np.float32)
    cutoff = max(0.08, float(np.percentile(ink, 80)) * 0.45)
    return ink > cutoff


def _mask_match_score(
    query_mask: np.ndarray,
    candidate_mask: np.ndarray,
    dilation_radius: int,
) -> tuple[float, float, float, float]:
    query_count = int(query_mask.sum())
    candidate_count = int(candidate_mask.sum())
    if query_count == 0 or candidate_count == 0:
        return 0.0, 0.0, 0.0, 0.0

    query_dilated = _dilate_mask(query_mask, dilation_radius)
    candidate_dilated = _dilate_mask(candidate_mask, dilation_radius)
    coverage = float(np.logical_and(query_mask, candidate_dilated).sum()) / float(query_count)
    precision = float(np.logical_and(candidate_mask, query_dilated).sum()) / float(candidate_count)
    ink_ratio = candidate_count / float(query_count)
    ink_balance = min(ink_ratio, 1.0 / max(ink_ratio, 1e-6))
    score = 0.50 * coverage + 0.35 * precision + 0.15 * ink_balance
    return float(score), float(coverage), float(precision), float(ink_balance)


def _is_non_symbol_region(
    drawing_gray: np.ndarray,
    box: tuple[int, int, int, int],
    config: TemplateVerifierConfig,
) -> bool:
    x, y, w, h = box
    cx = x + w / 2.0
    cy = y + h / 2.0
    margin = max(12, int(round(max(drawing_gray.shape) * config.border_margin_ratio)))
    if cx < margin or cy < margin or cx > drawing_gray.shape[1] - margin or cy > drawing_gray.shape[0] - margin:
        return True

    pad_x = max(4, w // 2)
    pad_y = max(4, h // 2)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(drawing_gray.shape[1], x + w + pad_x)
    y1 = min(drawing_gray.shape[0], y + h + pad_y)
    context = _foreground_mask(drawing_gray[y0:y1, x0:x1])
    if context.size == 0:
        return True

    row_density = context.mean(axis=1)
    col_density = context.mean(axis=0)
    ruled_rows = float(np.mean(row_density > 0.55))
    ruled_cols = float(np.mean(col_density > 0.55))
    return (ruled_rows + ruled_cols) > config.ruled_region_threshold


def _crop_gray(gray: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    if x < 0 or y < 0 or x + w > gray.shape[1] or y + h > gray.shape[0]:
        return np.empty((0, 0), dtype=np.float32)
    return gray[y : y + h, x : x + w]


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    resized = image.resize((width, height), Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8) > 0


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


def _box_from_candidate(candidate: Any) -> tuple[int, int, int, int] | None:
    if isinstance(candidate, dict):
        box = candidate.get("bbox", candidate)
        try:
            return int(box["x"]), int(box["y"]), int(box["w"]), int(box["h"])
        except (KeyError, TypeError, ValueError):
            return None

    try:
        return int(candidate.x), int(candidate.y), int(candidate.w), int(candidate.h)
    except AttributeError:
        return None


def _set_metric(candidate: Any, key: str, value: Any) -> None:
    if isinstance(candidate, dict):
        candidate[key] = value
        return
    try:
        setattr(candidate, key, value)
    except AttributeError:
        pass
