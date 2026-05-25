from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import warnings

import numpy as np
from PIL import Image


def deep_similarity_heatmaps(
    pattern_crop: np.ndarray,
    drawing: np.ndarray,
    backend: str,
    scales: tuple[float, ...],
) -> list[dict]:
    """Create cosine heatmaps from dense ResNet or DINOv2 feature maps.

    This module is imported lazily so the app can start before a user selects
    a deep backend. Model dependencies and weights are required at inference.
    """

    import torch
    import torch.nn.functional as F

    # The extractor is loaded lazily because HuggingFace Spaces should start
    # the UI before a user chooses the heavier ResNet/DINOv2 backend.
    extractor = _load_extractor(backend)
    drawing_tensor, drawing_size = _image_tensor(
        drawing,
        divisor=extractor.divisor,
        device=extractor.device,
    )
    with _suppress_optional_backend_warnings(), torch.inference_mode():
        drawing_feat = extractor(drawing_tensor)
        drawing_feat = F.normalize(drawing_feat, dim=1)

    heatmaps: list[dict] = []
    for scale in scales:
        # Multi-scale matching handles cases where the uploaded crop and the
        # symbol in the drawing are not the exact same pixel size.
        query = _resize_array(pattern_crop, scale)
        if query.shape[0] < extractor.divisor or query.shape[1] < extractor.divisor:
            continue
        if query.shape[0] >= drawing.shape[0] or query.shape[1] >= drawing.shape[1]:
            continue

        query_tensor, _ = _image_tensor(query, divisor=extractor.divisor, device=extractor.device)
        with _suppress_optional_backend_warnings(), torch.inference_mode():
            query_feat = extractor(query_tensor)
            query_feat = F.normalize(query_feat, dim=1)
            # Treat the query feature map as a convolution kernel. This is much
            # faster than extracting features for every possible window by hand.
            kernel = query_feat[0:1]
            if kernel.shape[-2] > drawing_feat.shape[-2] or kernel.shape[-1] > drawing_feat.shape[-1]:
                continue
            response = F.conv2d(drawing_feat, kernel)
            response = response / float(kernel.shape[1] * kernel.shape[2] * kernel.shape[3])
            heatmap = response[0, 0].detach().cpu().numpy().astype(np.float32)

        heatmaps.append(
            {
                "heatmap": heatmap,
                "width": query.shape[1],
                "height": query.shape[0],
                "scale": scale,
                "stride_x": drawing_size[0] / max(1, drawing_feat.shape[-1]),
                "stride_y": drawing_size[1] / max(1, drawing_feat.shape[-2]),
            }
        )
    return heatmaps


class ResNetExtractor:
    divisor = 16

    def __init__(self) -> None:
        import torch
        import torchvision.models as models

        self.device = _best_device()
        # Layer2 keeps more spatial detail than deeper layers, which matters for
        # small schematic symbols where exact geometry is more useful than class
        # semantics.
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        self.net = torch.nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
        ).eval().to(self.device)

    def __call__(self, tensor):
        return self.net(tensor)


class DinoV2Extractor:
    divisor = 14

    def __init__(self) -> None:
        import torch

        self.device = _best_device()
        # DINOv2 is useful as a second backend because its patch tokens are more
        # invariant to drawing style changes, though it is slower on CPU.
        with _suppress_optional_backend_warnings():
            self.net = torch.hub.load(
                "facebookresearch/dinov2",
                "dinov2_vits14",
                trust_repo=True,
            ).eval().to(self.device)

    def __call__(self, tensor):
        import torch

        features = self.net.forward_features(tensor)
        tokens = features["x_norm_patchtokens"]
        h = tensor.shape[-2] // self.divisor
        w = tensor.shape[-1] // self.divisor
        return tokens.transpose(1, 2).reshape(tensor.shape[0], -1, h, w)


@lru_cache(maxsize=2)
def _load_extractor(backend: str):
    if backend == "dinov2":
        return DinoV2Extractor()
    return ResNetExtractor()


def _best_device():
    import torch

    # Use GPU automatically when available, while keeping the same code path
    # runnable on free CPU Spaces.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@contextmanager
def _suppress_optional_backend_warnings():
    with warnings.catch_warnings():
        # xFormers only accelerates DINOv2 attention; absence should not scare
        # users because the backend still works without it.
        warnings.filterwarnings("ignore", message="xFormers is not available.*", category=UserWarning)
        yield


def _image_tensor(gray: np.ndarray, divisor: int, device):
    import torch

    h, w = gray.shape
    # Feature extractors require dimensions divisible by their patch/stride
    # size, so resize once here and report the resulting stride for bbox mapping.
    h2 = max(divisor, (h // divisor) * divisor)
    w2 = max(divisor, (w // divisor) * divisor)
    image = Image.fromarray(np.clip(gray * 255.0, 0, 255).astype(np.uint8), mode="L").convert("RGB")
    image = image.resize((w2, h2), Image.Resampling.BICUBIC)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    return tensor, (w2, h2)


def _resize_array(gray: np.ndarray, scale: float) -> np.ndarray:
    h, w = gray.shape
    image = Image.fromarray(np.clip(gray * 255.0, 0, 255).astype(np.uint8), mode="L")
    resized = image.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float32) / 255.0
