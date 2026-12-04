from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from defect_detection.dinomaly import DinomalyConfig, DinomalyModel
from defect_detection.export import (
    OnnxAnomalyRunner,
    benchmark_runner_latency,
    export_dinomaly_onnx,
    verify_export_parity,
)


def _tiny_dinomaly() -> DinomalyModel:
    torch.manual_seed(0)
    cfg = DinomalyConfig(backbone_name="dinov2_vits14_reg", decoder_depth=2, gaussian_sigma=1.5)
    return DinomalyModel(config=cfg, pretrained=False, device="cpu").eval()


def test_onnx_export_parity_nan_rejection_and_latency(tmp_path: Path) -> None:
    model = _tiny_dinomaly()
    onnx_path = export_dinomaly_onnx(model, tmp_path / "model.onnx", batch_size=1, opset_version=17)
    assert onnx_path.exists()

    rng = np.random.default_rng(42)
    sample = rng.standard_normal((1, 3, 392, 392)).astype(np.float32) * 0.25
    runner = OnnxAnomalyRunner(onnx_path, providers=["CPUExecutionProvider"])
    parity = verify_export_parity(model, runner, sample, max_abs_tol=1e-3)
    assert parity["passed"] is True
    assert parity["finite"] is True

    def nan_runner(_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.array([np.nan], dtype=np.float32), np.full((1, 28, 28), np.nan, dtype=np.float32)

    bad = verify_export_parity(model, nan_runner, sample, max_abs_tol=1e-2)
    assert bad["finite"] is False
    assert bad["passed"] is False

    lat = benchmark_runner_latency(runner, sample, warmup=1, iters=2)
    assert lat["p50_ms"] > 0.0
    assert lat["throughput_ips"] > 0.0
