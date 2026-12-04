from __future__ import annotations

import torch

from defect_detection.backbones import DINOv2FeatureExtractor


def test_dinov2_feature_extractor_multiscale_and_concat() -> None:
    x = torch.randn(2, 3, 392, 392, dtype=torch.float32)
    ext = DINOv2FeatureExtractor("dinov2_vits14_reg", pretrained=False, image_size=392)
    maps, bottleneck = ext.extract_multiscale(x)
    assert len(maps) == 2
    assert maps[0].shape == (2, 384, 28, 28)
    assert maps[1].shape == (2, 384, 28, 28)
    assert bottleneck.shape == (2, 784, 384)
    cat = ext(x)
    assert cat.shape == (2, 768, 28, 28)
    assert torch.isfinite(cat).all()
