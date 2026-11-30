from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from defect_detection.export import (
    OnnxAnomalyRunner,
    benchmark_end_to_end_pipeline,
    benchmark_runner_latency,
    export_dinomaly_onnx,
    verify_export_parity,
)
from defect_detection.models import DinomalyConfig, DinomalyModel


def _tiny_dinomaly() -> DinomalyModel:
    torch.manual_seed(0)
    cfg = DinomalyConfig(
        backbone_name="dinov2_vits14_reg",
        decoder_depth=2,
        gaussian_sigma=1.5,
    )
    return DinomalyModel(config=cfg, pretrained=False, device="cpu").eval()


def test_onnx_export_parity_pass_and_nan_rejection(tmp_path: Path) -> None:
    model = _tiny_dinomaly()
    onnx_path = export_dinomaly_onnx(model, tmp_path / "model.onnx", batch_size=1, opset_version=17)
    assert onnx_path.exists()

    rng = np.random.default_rng(42)
    sample = rng.standard_normal((1, 3, 392, 392)).astype(np.float32) * 0.25
    runner = OnnxAnomalyRunner(onnx_path, providers=["CPUExecutionProvider"])
    parity = verify_export_parity(model, runner, sample, max_abs_tol=1e-3)
    assert parity["passed"] is True
    assert parity["finite"] is True
    assert parity["score_max_abs_diff"] <= 1e-3
    assert parity["grid_max_abs_diff"] <= 1e-3

    def nan_runner(_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.array([np.nan], dtype=np.float32), np.full((1, 28, 28), np.nan, dtype=np.float32)

    bad = verify_export_parity(model, nan_runner, sample, max_abs_tol=1e-2)
    assert bad["finite"] is False
    assert bad["passed"] is False


def test_onnx_runner_predict_bgr_and_end_to_end_benchmark(tmp_path: Path) -> None:
    model = _tiny_dinomaly()
    onnx_path = export_dinomaly_onnx(model, tmp_path / "model.onnx", batch_size=1, opset_version=17)
    runner = OnnxAnomalyRunner(onnx_path, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(3)
    img_bgr = rng.integers(0, 255, size=(392, 392, 3), dtype=np.uint8)
    pt_pred = model.predict_bgr(img_bgr, compute_map=True)
    ort_pred = runner.predict_bgr(
        img_bgr,
        image_size=model.config.image_size,
        gaussian_sigma=model.config.gaussian_sigma,
        compute_map=True,
    )
    assert pytest.approx(ort_pred.image_score, abs=1e-3) == pt_pred.image_score
    assert ort_pred.anomaly_map.shape == pt_pred.anomaly_map.shape
    assert np.max(np.abs(ort_pred.anomaly_map - pt_pred.anomaly_map)) <= 1e-3

    lat = benchmark_runner_latency(
        runner,
        np.zeros((1, 3, 392, 392), dtype=np.float32),
        warmup=1,
        iters=2,
    )
    assert lat["p50_ms"] > 0.0
    assert lat["throughput_ips"] > 0.0

    ok, encoded = cv2.imencode(".png", img_bgr)
    assert ok
    e2e = benchmark_end_to_end_pipeline(
        runner,
        encoded.tobytes(),
        image_size=392,
        gaussian_sigma=1.5,
        warmup=1,
        iters=3,
    )
    for key in (
        "decode_p50_ms",
        "preprocess_p50_ms",
        "infer_p50_ms",
        "postprocess_p50_ms",
        "total_p50_ms",
        "total_p99_ms",
        "throughput_ips",
    ):
        assert np.isfinite(e2e[key]) and e2e[key] > 0.0
