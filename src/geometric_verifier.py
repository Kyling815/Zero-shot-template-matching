from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps


@dataclass
class GeometricVerifierConfig:
    verifier_enabled: bool = True
    normalized_size: int = 128
    padding: int = 6
    min_component_area_ratio: float = 0.0008
    max_noise_area: int = 4
    chamfer_threshold: float = 0.45
    component_threshold: float = 0.25
    final_geometric_threshold: float = 0.55
    w_chamfer: float = 0.62
    w_component: float = 0.28
    extra_component_penalty_weight: float = 0.38
    missing_component_penalty_weight: float = 0.38
    max_extra_component_penalty: float = 0.18
    max_missing_component_penalty: float = 0.18
    small_circular_component_area_range: tuple[float, float] = (0.001, 0.05)
    circularity_threshold: float = 0.60
    chamfer_distance_cap: float = 0.16
    point_sample_limit: int = 1200
    debug_visualization: bool = False
    debug_output_dir: str | None = None


@dataclass
class ComponentDescriptor:
    area_ratio: float
    centroid: tuple[float, float]
    bbox: tuple[float, float, float, float]
    width_height_ratio: float
    circularity: float
    is_small_circular: bool


@dataclass
class GeometryFeatures:
    mask: np.ndarray
    components: list[ComponentDescriptor]
    holes: list[ComponentDescriptor]


def verify_candidates(
    drawing_image: Image.Image | np.ndarray,
    query_pattern_image: Image.Image | np.ndarray,
    candidate_boxes: Iterable[Any],
    config: GeometricVerifierConfig | dict | None = None,
) -> list[Any]:
    """Filter post-NMS candidates with generic binary geometry checks.

    The function accepts detector ``Detection`` objects or dict-like boxes with
    ``x/y/w/h`` or ``bbox`` fields. Kept objects preserve their original
    coordinates and feature confidence; geometric metrics are attached when the
    object supports attributes, or inserted into copied dictionaries.
    """

    cfg = _coerce_config(config)
    candidates = list(candidate_boxes)
    if not cfg.verifier_enabled:
        return candidates

    drawing_gray = _to_gray_float(drawing_image)
    query_features = _extract_geometry(query_pattern_image, cfg)
    verified: list[Any] = []
    rejected_debug: list[dict[str, Any]] = []

    for index, candidate in enumerate(candidates):
        box = _box_from_candidate(candidate)
        if box is None:
            continue

        crop = _crop_box(drawing_gray, box)
        if crop.size == 0:
            rejected_debug.append({"index": index, "reason": "empty_crop"})
            continue

        metrics = score_geometry(
            query_pattern_image=query_features,
            candidate_image=crop,
            config=cfg,
        )
        keep = bool(metrics["accepted"])
        candidate_out = _with_metrics(candidate, metrics)
        if keep:
            verified.append(candidate_out)
        else:
            rejected_debug.append(
                {
                    "index": index,
                    "box": box,
                    "reason": metrics["rejected_reason"],
                    "final_score": metrics["final_score"],
                }
            )

    if cfg.debug_visualization:
        _write_debug_images(query_features, drawing_gray, candidates, rejected_debug, cfg)
    return verified


def score_geometry(
    query_pattern_image: Image.Image | np.ndarray | GeometryFeatures,
    candidate_image: Image.Image | np.ndarray | GeometryFeatures,
    config: GeometricVerifierConfig | dict | None = None,
) -> dict[str, float | str | bool]:
    """Score geometric similarity between a query pattern and one candidate crop."""

    cfg = _coerce_config(config)
    query = (
        query_pattern_image
        if isinstance(query_pattern_image, GeometryFeatures)
        else _extract_geometry(query_pattern_image, cfg)
    )
    candidate = (
        candidate_image
        if isinstance(candidate_image, GeometryFeatures)
        else _extract_geometry(candidate_image, cfg)
    )

    chamfer_similarity = _symmetric_chamfer_similarity(query.mask, candidate.mask, cfg)
    component_similarity, extra_penalty, missing_penalty = _component_similarity(
        query.components,
        candidate.components,
        cfg,
    )
    hole_similarity, extra_hole_penalty, missing_hole_penalty = _component_similarity(
        query.holes,
        candidate.holes,
        cfg,
    )
    residual_extra_penalty, residual_missing_penalty = _residual_geometry_penalties(
        query.mask,
        candidate.mask,
        cfg,
    )
    extra_penalty = max(extra_penalty, extra_hole_penalty, residual_extra_penalty)
    missing_penalty = max(missing_penalty, missing_hole_penalty, residual_missing_penalty)
    component_similarity = min(component_similarity, hole_similarity)
    final_score = (
        cfg.w_chamfer * chamfer_similarity
        + cfg.w_component * component_similarity
        - cfg.extra_component_penalty_weight * extra_penalty
        - cfg.missing_component_penalty_weight * missing_penalty
    )
    final_score = float(np.clip(final_score, 0.0, 1.0))
    if extra_penalty > cfg.max_extra_component_penalty or missing_penalty > cfg.max_missing_component_penalty:
        final_score = min(final_score, cfg.final_geometric_threshold - 1e-6)

    accepted = (
        chamfer_similarity >= cfg.chamfer_threshold
        and component_similarity >= cfg.component_threshold
        and final_score >= cfg.final_geometric_threshold
        and extra_penalty <= cfg.max_extra_component_penalty
        and missing_penalty <= cfg.max_missing_component_penalty
    )
    reason = ""
    if not accepted:
        if extra_penalty > cfg.max_extra_component_penalty:
            reason = "extra_geometry"
        elif missing_penalty > cfg.max_missing_component_penalty:
            reason = "missing_geometry"
        elif chamfer_similarity < cfg.chamfer_threshold:
            reason = "chamfer_mismatch"
        elif component_similarity < cfg.component_threshold:
            reason = "component_mismatch"
        else:
            reason = "geometric_score_below_threshold"

    return {
        "geometric_score": final_score,
        "chamfer_score": float(chamfer_similarity),
        "component_score": float(component_similarity),
        "hole_score": float(hole_similarity),
        "extra_component_penalty": float(extra_penalty),
        "missing_component_penalty": float(missing_penalty),
        "final_score": final_score,
        "accepted": accepted,
        "rejected_reason": reason,
    }


def _coerce_config(config: GeometricVerifierConfig | dict | None) -> GeometricVerifierConfig:
    if isinstance(config, GeometricVerifierConfig):
        return config
    if isinstance(config, dict):
        return GeometricVerifierConfig(**config)
    return GeometricVerifierConfig()


def _extract_geometry(
    image: Image.Image | np.ndarray,
    config: GeometricVerifierConfig,
) -> GeometryFeatures:
    gray = _to_gray_float(image)
    mask = _binary_ink_mask(gray)
    mask = _remove_small_components(mask, _min_component_area(mask.shape, config))
    mask = _crop_foreground_mask(mask, config.padding)
    mask = _resize_mask(mask, config.normalized_size)
    mask = _remove_small_components(mask, _min_component_area(mask.shape, config))
    return GeometryFeatures(
        mask=mask,
        components=_component_descriptors(mask, config),
        holes=_hole_descriptors(mask, config),
    )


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


def _binary_ink_mask(gray: np.ndarray) -> np.ndarray:
    ink = 1.0 - gray.astype(np.float32)
    if ink.size == 0:
        return np.zeros((1, 1), dtype=bool)

    otsu = _otsu_threshold(ink)
    percentile_cutoff = float(np.percentile(ink, 78)) * 0.55
    cutoff = max(0.08, min(otsu, percentile_cutoff) if otsu > 0 else percentile_cutoff)
    return ink > cutoff


def _otsu_threshold(values: np.ndarray) -> float:
    hist, edges = np.histogram(values.ravel(), bins=128, range=(0.0, 1.0))
    total = float(values.size)
    if total <= 0:
        return 0.0
    centers = (edges[:-1] + edges[1:]) * 0.5
    weight_bg = np.cumsum(hist).astype(np.float64)
    weight_fg = total - weight_bg
    mean_bg = np.cumsum(hist * centers) / np.maximum(weight_bg, 1.0)
    mean_fg = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(weight_fg, 1.0)
    variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    return float(centers[int(np.argmax(variance))])


def _crop_foreground_mask(mask: np.ndarray, pad: int) -> np.ndarray:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((1, 1), dtype=bool)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(mask.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(mask.shape[1], int(xs.max()) + pad + 1)
    return mask[y0:y1, x0:x1]


def _resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    resized = image.resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8) > 0


def _min_component_area(shape: tuple[int, int], config: GeometricVerifierConfig) -> int:
    return max(int(config.max_noise_area), int(round(shape[0] * shape[1] * config.min_component_area_ratio)))


def _remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    labels, components = _connected_components(mask)
    cleaned = np.zeros_like(mask, dtype=bool)
    for label, pixels in enumerate(components, start=1):
        if len(pixels) >= min_area:
            cleaned[labels == label] = True
    return cleaned


def _connected_components(mask: np.ndarray) -> tuple[np.ndarray, list[list[tuple[int, int]]]]:
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    components: list[list[tuple[int, int]]] = []
    label = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or labels[y, x] != 0:
                continue
            label += 1
            stack = [(y, x)]
            labels[y, x] = label
            pixels: list[tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                pixels.append((cy, cx))
                for ny in range(max(0, cy - 1), min(h, cy + 2)):
                    for nx in range(max(0, cx - 1), min(w, cx + 2)):
                        if mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = label
                            stack.append((ny, nx))
            components.append(pixels)
    return labels, components


def _component_descriptors(
    mask: np.ndarray,
    config: GeometricVerifierConfig,
) -> list[ComponentDescriptor]:
    _, components = _connected_components(mask)
    descriptors: list[ComponentDescriptor] = []
    total_area = float(mask.shape[0] * mask.shape[1])
    for pixels in components:
        coords = np.asarray(pixels, dtype=np.float32)
        ys = coords[:, 0]
        xs = coords[:, 1]
        area = float(len(pixels))
        y0, y1 = float(ys.min()), float(ys.max() + 1)
        x0, x1 = float(xs.min()), float(xs.max() + 1)
        width = max(1.0, x1 - x0)
        height = max(1.0, y1 - y0)
        area_ratio = area / total_area
        circularity = _component_circularity(mask, pixels)
        is_small_circular = (
            config.small_circular_component_area_range[0]
            <= area_ratio
            <= config.small_circular_component_area_range[1]
            and circularity >= config.circularity_threshold
        )
        descriptors.append(
            ComponentDescriptor(
                area_ratio=area_ratio,
                centroid=(float((xs.mean() + 0.5) / mask.shape[1]), float((ys.mean() + 0.5) / mask.shape[0])),
                bbox=(x0 / mask.shape[1], y0 / mask.shape[0], x1 / mask.shape[1], y1 / mask.shape[0]),
                width_height_ratio=width / height,
                circularity=circularity,
                is_small_circular=is_small_circular,
            )
        )
    return descriptors


def _hole_descriptors(
    mask: np.ndarray,
    config: GeometricVerifierConfig,
) -> list[ComponentDescriptor]:
    inverse = ~mask
    labels, components = _connected_components(inverse)
    hole_mask = np.zeros_like(mask, dtype=bool)
    min_area = _min_component_area(mask.shape, config)
    h, w = mask.shape

    for label, pixels in enumerate(components, start=1):
        touches_border = any(y == 0 or x == 0 or y == h - 1 or x == w - 1 for y, x in pixels)
        if touches_border or len(pixels) < min_area:
            continue
        component_mask = labels == label
        # Only keep holes that are mostly surrounded by foreground. This avoids
        # treating large open whitespace pockets between unrelated wires as
        # semantic bubbles.
        ring = _dilate_mask(component_mask, radius=2) & ~component_mask
        if ring.sum() == 0:
            continue
        surround_ratio = float(np.logical_and(ring, mask).sum()) / float(ring.sum())
        if surround_ratio >= 0.45:
            hole_mask |= component_mask

    return _component_descriptors(hole_mask, config)


def _component_circularity(mask: np.ndarray, pixels: list[tuple[int, int]]) -> float:
    area = float(len(pixels))
    perimeter = 0
    h, w = mask.shape
    for y, x in pixels:
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if ny < 0 or nx < 0 or ny >= h or nx >= w or not mask[ny, nx]:
                perimeter += 1
    if perimeter <= 0:
        return 0.0
    return float(np.clip(4.0 * np.pi * area / float(perimeter * perimeter), 0.0, 1.0))


def _symmetric_chamfer_similarity(
    query_mask: np.ndarray,
    candidate_mask: np.ndarray,
    config: GeometricVerifierConfig,
) -> float:
    query_points = _mask_points(query_mask, config.point_sample_limit)
    candidate_points = _mask_points(candidate_mask, config.point_sample_limit)
    if query_points.size == 0 or candidate_points.size == 0:
        return 0.0

    q_to_c = _mean_nearest_distance(query_points, candidate_points)
    c_to_q = _mean_nearest_distance(candidate_points, query_points)
    distance = 0.5 * (q_to_c + c_to_q)
    chamfer = float(np.clip(1.0 - distance / max(config.chamfer_distance_cap, 1e-6), 0.0, 1.0))
    # Mean Chamfer can dilute a small but meaningful extra structure. The
    # bidirectional overlap cap keeps the score honest for XOR/XNOR-like cases
    # without naming any symbol class.
    return min(chamfer, _mask_overlap_similarity(query_mask, candidate_mask, radius=3))


def _mask_overlap_similarity(query_mask: np.ndarray, candidate_mask: np.ndarray, radius: int) -> float:
    query_count = int(query_mask.sum())
    candidate_count = int(candidate_mask.sum())
    if query_count == 0 or candidate_count == 0:
        return 0.0

    query_dilated = _dilate_mask(query_mask, radius)
    candidate_dilated = _dilate_mask(candidate_mask, radius)
    query_coverage = float(np.logical_and(query_mask, candidate_dilated).sum()) / float(query_count)
    candidate_precision = float(np.logical_and(candidate_mask, query_dilated).sum()) / float(candidate_count)
    return float(min(query_coverage, candidate_precision))


def _residual_geometry_penalties(
    query_mask: np.ndarray,
    candidate_mask: np.ndarray,
    config: GeometricVerifierConfig,
) -> tuple[float, float]:
    query_dilated = _dilate_mask(query_mask, radius=3)
    candidate_dilated = _dilate_mask(candidate_mask, radius=3)
    extra = np.logical_and(candidate_mask, ~query_dilated)
    missing = np.logical_and(query_mask, ~candidate_dilated)
    extra = _remove_small_components(extra, _min_component_area(extra.shape, config))
    missing = _remove_small_components(missing, _min_component_area(missing.shape, config))

    candidate_count = max(int(candidate_mask.sum()), 1)
    query_count = max(int(query_mask.sum()), 1)
    extra_area_penalty = min(1.0, 4.0 * float(extra.sum()) / float(candidate_count))
    missing_area_penalty = min(1.0, 4.0 * float(missing.sum()) / float(query_count))

    extra_circular = sum(1 for component in _component_descriptors(extra, config) if component.is_small_circular)
    missing_circular = sum(1 for component in _component_descriptors(missing, config) if component.is_small_circular)
    extra_penalty = min(1.0, extra_area_penalty + 0.35 * extra_circular)
    missing_penalty = min(1.0, missing_area_penalty + 0.35 * missing_circular)
    return extra_penalty, missing_penalty


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    padded = np.pad(mask, ((radius, radius), (radius, radius)), mode="constant")
    output = np.zeros_like(mask, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            output |= padded[
                radius + dy : radius + dy + mask.shape[0],
                radius + dx : radius + dx + mask.shape[1],
            ]
    return output


def _mask_points(mask: np.ndarray, limit: int) -> np.ndarray:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)
    points = np.column_stack(
        [
            (xs.astype(np.float32) + 0.5) / float(mask.shape[1]),
            (ys.astype(np.float32) + 0.5) / float(mask.shape[0]),
        ]
    )
    if len(points) <= limit:
        return points
    indices = np.linspace(0, len(points) - 1, num=limit, dtype=np.int32)
    return points[indices]


def _mean_nearest_distance(source: np.ndarray, target: np.ndarray, chunk: int = 256) -> float:
    distances: list[np.ndarray] = []
    for start in range(0, len(source), chunk):
        part = source[start : start + chunk]
        delta = part[:, None, :] - target[None, :, :]
        nearest = np.sqrt(np.min(np.sum(delta * delta, axis=2), axis=1))
        distances.append(nearest)
    return float(np.concatenate(distances).mean())


def _component_similarity(
    query_components: list[ComponentDescriptor],
    candidate_components: list[ComponentDescriptor],
    config: GeometricVerifierConfig,
) -> tuple[float, float, float]:
    if not query_components and not candidate_components:
        return 1.0, 0.0, 0.0
    if not query_components or not candidate_components:
        return 0.0, float(bool(candidate_components)), float(bool(query_components))

    matches, unmatched_query, unmatched_candidate = _match_components(query_components, candidate_components)
    if matches:
        mean_cost = float(np.mean([cost for _, _, cost in matches]))
        base_similarity = float(np.clip(1.0 - mean_cost, 0.0, 1.0))
    else:
        base_similarity = 0.0

    extra_count = len(unmatched_candidate)
    missing_count = len(unmatched_query)
    extra_small = sum(1 for idx in unmatched_candidate if candidate_components[idx].is_small_circular)
    missing_small = sum(1 for idx in unmatched_query if query_components[idx].is_small_circular)

    total = max(len(query_components), len(candidate_components), 1)
    extra_penalty = min(1.0, (extra_count + extra_small) / float(total))
    missing_penalty = min(1.0, (missing_count + missing_small) / float(total))
    count_penalty = 0.45 * (extra_penalty + missing_penalty)
    return float(np.clip(base_similarity - count_penalty, 0.0, 1.0)), extra_penalty, missing_penalty


def _match_components(
    query_components: list[ComponentDescriptor],
    candidate_components: list[ComponentDescriptor],
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    pairs: list[tuple[float, int, int]] = []
    for qi, query in enumerate(query_components):
        for ci, candidate in enumerate(candidate_components):
            cost = _component_cost(query, candidate)
            if cost <= 0.75:
                pairs.append((cost, qi, ci))

    pairs.sort(key=lambda item: item[0])
    matched_query: set[int] = set()
    matched_candidate: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for cost, qi, ci in pairs:
        if qi in matched_query or ci in matched_candidate:
            continue
        matched_query.add(qi)
        matched_candidate.add(ci)
        matches.append((qi, ci, cost))

    return (
        matches,
        set(range(len(query_components))) - matched_query,
        set(range(len(candidate_components))) - matched_candidate,
    )


def _component_cost(query: ComponentDescriptor, candidate: ComponentDescriptor) -> float:
    centroid_dist = float(np.linalg.norm(np.asarray(query.centroid) - np.asarray(candidate.centroid)))
    area_ratio = abs(np.log((candidate.area_ratio + 1e-6) / (query.area_ratio + 1e-6)))
    area_cost = min(area_ratio / 1.6, 1.0)
    shape_cost = min(abs(np.log((candidate.width_height_ratio + 1e-6) / (query.width_height_ratio + 1e-6))) / 1.6, 1.0)
    circularity_cost = abs(candidate.circularity - query.circularity)
    return float(np.clip(0.45 * centroid_dist + 0.25 * area_cost + 0.20 * shape_cost + 0.10 * circularity_cost, 0.0, 1.0))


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


def _crop_box(gray: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(gray.shape[1], x + max(1, w))
    y1 = min(gray.shape[0], y + max(1, h))
    return gray[y0:y1, x0:x1]


def _with_metrics(candidate: Any, metrics: dict[str, float | str | bool]) -> Any:
    public_metrics = {
        key: metrics[key]
        for key in (
            "geometric_score",
            "chamfer_score",
            "component_score",
            "hole_score",
            "extra_component_penalty",
            "missing_component_penalty",
            "final_score",
            "rejected_reason",
        )
        if key in metrics
    }
    if isinstance(candidate, dict):
        merged = dict(candidate)
        merged.update(public_metrics)
        return merged

    for key, value in public_metrics.items():
        if key == "rejected_reason" and not value:
            continue
        try:
            setattr(candidate, key, value)
        except AttributeError:
            pass
    return candidate


def _write_debug_images(
    query: GeometryFeatures,
    drawing_gray: np.ndarray,
    candidates: list[Any],
    rejected: list[dict[str, Any]],
    config: GeometricVerifierConfig,
) -> None:
    if not config.debug_output_dir:
        return

    out_dir = Path(config.debug_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray((query.mask.astype(np.uint8) * 255), mode="L").save(out_dir / "query_binary_mask.png")

    for item in rejected:
        index = int(item["index"])
        if index >= len(candidates):
            continue
        box = _box_from_candidate(candidates[index])
        if box is None:
            continue
        crop = _crop_box(drawing_gray, box)
        if crop.size == 0:
            continue
        candidate = _extract_geometry(crop, config)
        Image.fromarray((candidate.mask.astype(np.uint8) * 255), mode="L").save(
            out_dir / f"candidate_{index:03d}_{item['reason']}.png"
        )
        overlay = np.zeros((config.normalized_size, config.normalized_size, 3), dtype=np.uint8)
        overlay[..., :] = 255
        overlay[np.logical_and(query.mask, ~candidate.mask)] = [255, 64, 64]
        overlay[np.logical_and(candidate.mask, ~query.mask)] = [64, 180, 255]
        overlay[np.logical_and(query.mask, candidate.mask)] = [32, 32, 32]
        Image.fromarray(overlay, mode="RGB").save(out_dir / f"candidate_{index:03d}_{item['reason']}_overlay.png")
