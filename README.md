# Zero-Shot Pattern Detection in Technical Drawings

This repository implements a zero-shot pattern detector for BOM-style technical drawings. A user uploads a query pattern image plus a drawing image, and the system returns matching bounding boxes with confidence scores, JSON output, and an annotated visualization.

The selected approach is **Deep Feature Similarity plus Binary Template Verification**: extract dense CNN/ViT features with ResNet or DINOv2, build a cosine-similarity heatmap, apply local maxima filtering, remove duplicates with NMS, filter non-symbol drawing regions, then verify each remaining box against the query foreground mask.

## Problem Analysis

The task is zero-shot pattern detection in black-and-white BOM/technical drawings. The query pattern can be arbitrary, so the system cannot rely on a fixed class list or retraining for each new symbol. This favors feature similarity over a conventional supervised detector.

The expected workflow is:

1. A user uploads one or more query pattern images.
2. A user uploads a larger technical drawing.
3. The system searches the drawing for regions visually similar to each query.
4. The system returns `(x, y, w, h)` bounding boxes, confidence scores, and an annotated drawing.

## Approach Rationale

Deep Feature Similarity is chosen because it turns both the query pattern and the drawing into dense visual feature maps. A CNN/ViT backbone such as ResNet or DINOv2 can describe local shape, edges, and layout more robustly than raw pixel matching, while still supporting arbitrary query images.

Why this approach fits the assignment:

- It is zero-shot: a new uploaded query can be matched immediately without model retraining.
- It avoids pattern-specific hardcoding and does not assume a fixed symbol taxonomy.
- Dense features preserve spatial layout, which is important for technical symbols.
- Cosine similarity heatmaps make the search process interpretable.
- Multi-scale matching handles moderate size differences between the query and drawing.
- NMS keeps output readable by removing duplicate boxes around the same symbol.
- A second-stage binary template verifier improves precision when deep features confuse symbols, borders, tables, or title-block fragments.

ResNet is included because it is relatively fast and easy to run locally. DINOv2 is included because ViT patch features can be more invariant to style changes, though it is slower on CPU and may need weights on first run.

CNN/ViT features alone can miss small but semantically important line geometry. For example, XOR and XNOR gates share the same main gate body, so their deep embeddings may be very close. XNOR adds an output bubble, which is small in pixel area but changes the symbol meaning. The verifier catches this by checking the foreground mask in both directions: an XOR query rejects an XNOR candidate for extra bubble geometry, while an XNOR query rejects an XOR candidate for missing bubble geometry.

## Pipeline

```mermaid
flowchart LR
    A["Pattern image"] --> B["Grayscale + autocontrast"]
    C["Drawing image"] --> B
    B --> D["Foreground crop for query"]
    B --> E["Max-side resize guard"]
    D --> F["Dense feature extraction"]
    E --> F
    F --> G["Cosine similarity heatmap"]
    G --> H["Local maxima"]
    H --> I["Candidate boxes"]
    I --> J["NMS"]
    J --> K["ROI/table filter"]
    K --> M["Binary template verification"]
    M --> L["BBox JSON"]
    M --> N["Annotated visualization"]
```

Step-by-step:

1. Preprocess the query and drawing with grayscale conversion, autocontrast, query foreground cropping, and optional drawing resize for latency.
2. Extract dense features from the drawing and query using either ResNet18 or DINOv2.
3. Slide the query feature map across the drawing feature map using cosine similarity.
4. Convert similarity responses into a heatmap where high values indicate likely pattern locations.
5. Keep local maxima from the heatmap as candidate boxes across multiple scales.
6. Convert local maxima to candidate boxes.
7. Apply non-maximum suppression (NMS) so duplicate boxes around the same symbol are removed.
8. Remove obvious non-symbol regions such as sheet borders, ruled BOM tables, and title-block fragments.
9. Verify each remaining candidate with tolerant binary template matching around the proposal location.
10. Return bbox JSON, confidence scores, template scores, a result summary, and an annotated visualization.

## Modules

### Preprocessing

- Converts input images to grayscale.
- Applies autocontrast to reduce scan/export variation.
- Crops whitespace around the query using foreground ink estimation.
- Resizes very large drawings to a configurable maximum side length for CPU latency.
- Maps final coordinates back to the original drawing size.

### Feature Extraction

- `resnet`: ImageNet-pretrained ResNet18 features up to `layer2`, preserving moderate spatial detail.
- `dinov2`: DINOv2 ViT-S/14 patch tokens for stronger feature invariance.

Only these two backends are exposed because the assignment explicitly requires ResNet/DINOv2.

### Matching

- For each configured scale, the query feature map is correlated over the drawing feature map.
- Cosine responses are robustly normalized into a `0..1` heatmap before thresholding.
- Local maxima provide candidate locations without returning every neighboring pixel.

### Post-Processing

- NMS removes duplicate detections across nearby locations and scales.
- Candidate boxes are filtered by `src/template_verifier.py` by default.
- The ROI/table filter rejects detections near sheet borders and in dense ruled regions, which removes many false positives from BOM tables and title blocks.
- The template verifier keeps the candidate in drawing coordinates, tries small local shifts and scales, and compares the query foreground mask against the actual drawing pixels.
- It scores query coverage, candidate precision, and foreground ink balance, so straight-line fragments and unrelated table cells do not pass just because ResNet gave them high feature similarity.
- The stricter `src/geometric_verifier.py` module is still available for experiments, but it is disabled by default because exact normalized geometry can be too brittle for messy schematic crops.
- Symmetric Chamfer distance compares query-to-candidate and candidate-to-query distances, so both missing strokes and extra strokes are penalized.
- Connected-component descriptors compare component area, centroid, bounding box shape, circularity, and small circular components.
- Residual mask checks penalize extra or missing foreground after tolerant dilation, which helps reject XOR/XNOR mismatches without hard-coding either class.

### Geometric Verifier Configuration

The verifier is currently disabled by default because real feature-proposal boxes can be approximate and may include wires, labels, or neighboring strokes. The stage is kept in the codebase for later tuning and can be enabled explicitly:

```python
detector = PatternDetector(DetectorConfig(verifier_enabled=True))
```

From the CLI, use `--enable-verifier` to run the second stage or tune it with `--geometry-threshold 0.60`. The Gradio app exposes the same controls as **Geometric verifier** and **Geometry threshold**.

When the strict verifier is disabled, the detector applies binary template verification by default. The older lightweight mask-overlap filter remains as a fallback if `template_verifier_enabled=False`.

Key config fields:

| Field | Purpose |
|---|---|
| `verifier_enabled` | Turns the second-stage geometry filter on or off. |
| `verifier_normalized_size` | Size used for normalized query/candidate masks, default `128`. |
| `verifier_final_geometric_threshold` | Minimum final geometry score required to keep a detection. |
| `verifier_chamfer_threshold` | Minimum symmetric Chamfer/overlap score. |
| `verifier_component_threshold` | Minimum connected-component consistency score. |
| `verifier_min_component_area_ratio` | Removes tiny noise components from normalized masks. |
| `verifier_max_noise_area` | Absolute small-component cleanup floor. |
| `verifier_max_extra_component_penalty` | Rejects candidates with too much unmatched extra foreground. |
| `verifier_max_missing_component_penalty` | Rejects candidates with too much missing query foreground. |
| `verifier_debug_visualization` | Enables optional debug mask export when paired with `verifier_debug_output_dir`. |
| `lightweight_shape_filter_enabled` | Keeps a tolerant mask-overlap filter active when the strict verifier is off. |
| `lightweight_shape_threshold` | Minimum tolerant shape-overlap score, default `0.42`. |
| `template_verifier_enabled` | Runs the default binary template verifier after NMS and confidence filtering. |
| `template_verifier_threshold` | Minimum template match score, default `0.52`. |
| `template_verifier_min_coverage` | Minimum fraction of query strokes covered by candidate strokes. |
| `template_verifier_min_precision` | Minimum fraction of candidate strokes explained by query strokes. |
| `roi_filter_enabled` | Rejects border/table/title-block regions before template verification. |
| `roi_border_margin_ratio` | Border band excluded from search, default `0.035`. |
| `roi_ruled_region_threshold` | Rule-line density threshold for table/title-block rejection. |

For lower-level tuning, instantiate `GeometricVerifierConfig` directly and call `verify_candidates(...)`. It exposes additional weights for extra and missing component penalties.

## Completion Status

Completed:

- Single-pattern detection through Gradio and CLI.
- Batch-pattern detection for multiple query images on one drawing.
- Required ResNet and DINOv2 feature backends.
- Multi-scale search, local maxima filtering, NMS, and geometric candidate verification.
- JSON output with `pattern_id`, bbox, confidence, scale, backend, and geometric verification scores.
- Annotated visualization with per-pattern colors.
- Result summary such as `X patterns found`, including per-pattern counts in batch mode.
- Synthetic examples plus tests for output formatting, detector post-processing, and XOR/XNOR-style geometry rejection.
- Hugging Face Spaces compatible Gradio entry point.

Not completed / known gaps:

- Rotation search is not implemented by default. Rotated symbols may be missed unless the uploaded query has the same orientation as the drawing symbol.
- Very large drawings are resized for CPU latency, which can reduce precision for tiny symbols.
- DINOv2 may require downloading weights on first run, so offline deployment requires cached weights.
- Confidence scores are relative similarity scores, not calibrated probabilities.
- Detection quality depends on threshold tuning for each drawing style; scanned or noisy drawings may need lower thresholds.
- There is no trained domain-specific model or labeled benchmark evaluation; the project focuses on zero-shot matching rather than supervised detection.

## Features

- Upload a pattern image and drawing image.
- Zero-shot inference without retraining or pattern-specific hardcoding.
- Bounding boxes in `(x, y, w, h)` format with confidence scores.
- Visualization with bounding boxes drawn directly on the drawing.
- JSON output for detections.
- Batch inference for multiple pattern images on one drawing.
- Controls for max image side, score threshold, and max detections.
- Controls for enabling/disabling geometric verification and tuning the geometry threshold.
- Gradio demo ready for Hugging Face Spaces.

## Repository Structure

```text
.
|-- app.py                       # Gradio/Hugging Face demo
|-- cli.py                       # Command-line inference
|-- src/
|   |-- detector.py              # Similarity heatmap, scale search, NMS integration
|   |-- deep_features.py         # ResNet/DINOv2 dense feature backends
|   |-- geometric_verifier.py    # Symmetric Chamfer + component geometry verifier
|   |-- template_verifier.py     # ROI filtering + tolerant binary template verifier
|   `-- visualization.py         # Bounding-box renderer
|-- scripts/generate_examples.py # Synthetic reviewer examples
|-- tests/test_detector.py       # Detector smoke tests
|-- tests/test_geometric_verifier.py # Synthetic geometry verifier tests
|-- tests/test_template_verifier.py # Template verifier tests
|-- examples/                    # Synthetic reviewer images
|-- outputs/                     # Local inference outputs
|-- DESIGN.md                    # Points to this merged README
|-- requirements.txt             # Runtime dependencies
`-- requirements-dev.txt         # Runtime + test dependencies
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/generate_examples.py
```

For local development and tests:

```bash
pip install -r requirements-dev.txt
pytest
```

## Run the Demo

```bash
python app.py
```

For Hugging Face Spaces, set the Space SDK to `gradio` and use `app.py` as the entry point.

Suggested starting settings:

```text
Backend: resnet
Confidence threshold: 0.70 to 0.75
Max detections: 20
Geometric verifier: disabled
Geometry threshold: 0.55
Template verifier: enabled
Template threshold: 0.52
ROI/table filter: enabled
```

## CLI Inference

Single pattern:

```bash
python cli.py --pattern examples/pattern_valve.png --drawing examples/drawing_demo.png --output outputs/valve.png --json outputs/valve.json --backend resnet
```

Enable geometric verification for experiments:

```bash
python cli.py --pattern examples/pattern_valve.png --drawing examples/drawing_demo.png --backend resnet --enable-verifier
```

Disable the default template verifier for ablation:

```bash
python cli.py --pattern examples/pattern_valve.png --drawing examples/drawing_demo.png --backend resnet --disable-template-verifier
```

Batch patterns:

```bash
python cli.py --pattern examples/pattern_valve.png examples/pattern_diamond.png examples/pattern_bolt.png --drawing examples/drawing_demo.png --output outputs/batch.png --json outputs/batch.json --backend resnet
```

## Backend Notes

- `resnet`: uses ImageNet-pretrained ResNet18 feature maps. This requires `torch` and `torchvision`.
- `dinov2`: uses DINOv2 ViT-S/14 patch tokens through `torch.hub`; the first run may download weights. `xFormers` is optional, so the app can run DINOv2 without it.

### ResNet vs DINOv2

Both backends are used for the same purpose in this project: they convert the query pattern and drawing into dense visual features, then the detector compares those features with cosine similarity. The main difference is the kind of visual representation they produce.

| Aspect | ResNet | DINOv2 |
|---|---|---|
| Model type | Convolutional neural network (CNN), using ResNet18 | Vision Transformer (ViT), using DINOv2 ViT-S/14 |
| Training signal | Supervised ImageNet classification | Self-supervised visual representation learning |
| Feature shape | Grid-like convolutional feature maps | Patch-token features from transformer attention |
| Strengths | Faster, lighter, easier to run locally, good for clear edges and repeated shapes | More robust semantic and structural features, often better when symbols vary in style or scale |
| Trade-offs | Can be more sensitive to drawing style, line thickness, and local clutter | Slower on CPU and may download weights on first use |
| Best default use | Quick local testing, CPU inference, lightweight demos | Higher-quality matching when runtime and model download are acceptable |
| Project role | Practical baseline backend | Stronger zero-shot backend for harder drawings |

In short, ResNet is the faster and simpler option, while DINOv2 is the more powerful but heavier option.

## Output Format

```json
{
  "detections": [
    {
      "pattern_id": "pattern_0",
      "bbox": {"x": 91, "y": 110, "w": 82, "h": 74},
      "confidence": 0.7312,
      "scale": 1.0,
      "backend": "resnet",
      "geometric_score": 0.8421,
      "chamfer_score": 0.8614,
      "component_score": 0.9022,
      "final_score": 0.8421,
      "template_score": 0.7634,
      "template_coverage": 0.8121,
      "template_precision": 0.7044
    }
  ],
  "inference_time_s": 2.41
}
```

In batch mode, `pattern_id` maps detections back to the uploaded query order:

```text
pattern_0 -> first uploaded pattern
pattern_1 -> second uploaded pattern
pattern_2 -> third uploaded pattern
```

The app and CLI also print a result summary such as:

```text
16 patterns found (pattern_0: 10, pattern_1: 6)
```

## Hugging Face Spaces Deployment

Create a Gradio Space and upload the project files. The Space should include this metadata at the top of its Hugging Face README:

```yaml
---
title: Zero-Shot Technical Drawing Pattern Detection
emoji: search
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---
```

Upload at least:

```text
app.py
cli.py
requirements.txt
README.md
src/
scripts/
examples/
```

Do not upload local runtime files such as `.venv/`, `__pycache__/`, `.gradio/`, or `outputs/`.

## Limitations and Future Improvements

Current limitations:

- Rotation robustness is limited unless rotated query augmentation is enabled.
- Dense deep features can be slow on CPU for very high-resolution drawings.
- Thin-line technical symbols with very similar geometry can cause false positives.
- DINOv2 first run may need network access to download weights.
- Thresholds may need adjustment per drawing style.

Future improvements:

- Add rotation augmentation with an adaptive time budget.
- Use coarse-to-fine matching between DINOv2 proposals and ResNet refinement.
- Add drawing tiling for extremely high-resolution images.
- Benchmark on a curated set of scanned BOM examples with recall, precision, and latency.
