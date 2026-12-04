from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from defect_detection.dinomaly import (
    DinomalyConfig,
    DinomalyModel,
    DINOv2FeatureExtractor,
    train_dinomaly,
)
from defect_detection.export import OnnxAnomalyRunner, export_dinomaly_onnx, verify_export_parity
from defect_detection.metrics import evaluate_anomaly_predictions


def test_dinov2_extractor_and_metrics() -> None:
    x = torch.randn(2, 3, 392, 392, dtype=torch.float32)
    ext = DINOv2FeatureExtractor("dinov2_vits14_reg", pretrained=False, image_size=392)
    maps = ext.extract_multiscale(x)
    assert len(maps) == 2
    assert maps[0].shape == (2, 384, 28, 28)
    assert maps[1].shape == (2, 384, 28, 28)

    labels = np.array([0, 0, 1, 1], dtype=np.int32)
    scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)
    masks = np.zeros((4, 32, 32), dtype=np.uint8)
    masks[2, 8:16, 8:16] = 1
    masks[3, 12:20, 12:20] = 1
    amaps = np.full((4, 32, 32), 0.1, dtype=np.float32)
    amaps[2, 8:16, 8:16] = 0.9
    amaps[3, 12:20, 12:20] = 0.95
    res = evaluate_anomaly_predictions(labels, scores, masks, amaps)
    assert res["image_auroc"] == 1.0
    assert res["pixel_auroc"] == 1.0


def test_dinomaly_train_save_load_and_onnx_parity(tmp_path: Path) -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train_x = rng.standard_normal((4, 3, 392, 392)).astype(np.float32) * 0.1
    cfg = DinomalyConfig(
        backbone_name="dinov2_vits14_reg",
        decoder_depth=2,
        warmup_iters=2,
        lr=1e-3,
        final_lr=1e-4,
        gaussian_sigma=2.0,
    )
    model = DinomalyModel(config=cfg, pretrained=False, device="cpu")
    ckpt_path = tmp_path / "dinomaly.pt"
    stats = train_dinomaly(
        model,
        train_x,
        total_iters=4,
        batch_size=2,
        checkpoint_path=ckpt_path,
        save_every=2,
        log_every=0,
    )
    assert stats["steps"] == 4.0
    assert ckpt_path.exists()

    scores, maps = model.predict_tensors(train_x[:2], batch_size=2, compute_maps=True)
    assert scores.shape == (2,)
    assert maps is not None and maps.shape == (2, 392, 392)
    assert np.isfinite(scores).all() and np.isfinite(maps).all()

    reloaded = DinomalyModel.load(ckpt_path, pretrained=False, device="cpu")
    reloaded.encoder.load_state_dict(model.encoder.state_dict())
    r_scores, _ = reloaded.predict_tensors(train_x[:1], batch_size=1, compute_maps=False)
    assert pytest.approx(float(r_scores[0]), abs=1e-5) == float(scores[0])

    onnx_path = export_dinomaly_onnx(
        model, tmp_path / "dinomaly.onnx", batch_size=1, opset_version=17
    )
    runner = OnnxAnomalyRunner(onnx_path, providers=["CPUExecutionProvider"])
    parity = verify_export_parity(model, runner, train_x[:1], max_abs_tol=1e-3)
    assert parity["passed"] is True
    assert parity["finite"] is True
