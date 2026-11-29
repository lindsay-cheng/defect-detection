from __future__ import annotations

import torch

from defect_detection.backbones import (
    CNNFeatureExtractor,
    DINOv2FeatureExtractor,
    build_feature_extractor,
)


def test_cnn_feature_extractor_shapes_and_dtypes() -> None:
    x = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    ext_r18 = CNNFeatureExtractor("resnet18", pretrained=False)
    y_r18 = ext_r18(x)
    assert y_r18.shape == (2, 384, 28, 28)
    assert y_r18.dtype == torch.float32
    assert torch.isfinite(y_r18).all()

    ext_wrn = CNNFeatureExtractor("wide_resnet50_2", pretrained=False)
    y_wrn = ext_wrn(x)
    assert y_wrn.shape == (2, 1024, 28, 28)
    assert y_wrn.dtype == torch.float32
    assert torch.isfinite(y_wrn).all()

    if torch.backends.mps.is_available():
        ext_mps = CNNFeatureExtractor("wide_resnet50_2", pretrained=False).to("mps")
        y_mps = ext_mps(x.to("mps"))
        assert y_mps.shape == (2, 1024, 28, 28)
        assert y_mps.device.type == "mps"
        assert torch.isfinite(y_mps).all()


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

    built = build_feature_extractor("dinov2_vits14_reg", pretrained=False)
    assert isinstance(built, DINOv2FeatureExtractor)
