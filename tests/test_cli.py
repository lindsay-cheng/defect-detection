from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from defect_detection.cli import bench_main, calibrate_main, export_main, inspect_main, train_main


def _make_mvtec_fixture(root: Path) -> None:
    rng = np.random.default_rng(1)
    base = np.full((64, 64, 3), 120, dtype=np.uint8)
    for i in range(6):
        noise = rng.integers(-2, 3, size=(64, 64, 3), dtype=np.int16)
        img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        p = root / "bottle" / "train" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img)

    good_p = root / "bottle" / "test" / "good" / "000.png"
    good_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(good_p), base)

    bad = base.copy()
    bad[16:48, 16:48] = np.array([250, 10, 10], dtype=np.uint8)
    bad_p = root / "bottle" / "test" / "broken" / "001.png"
    bad_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(bad_p), bad)

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255
    mask_p = root / "bottle" / "ground_truth" / "broken" / "001_mask.png"
    mask_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(mask_p), mask)


def test_cli_train_calibrate_export_bench_and_inspect_roundtrip(tmp_path: Path) -> None:
    data_root = tmp_path / "mvtec"
    _make_mvtec_fixture(data_root)
    ckpt = tmp_path / "dinomaly.pt"
    conf = tmp_path / "conf.json"
    out_json = tmp_path / "bench.json"
    onnx_out = tmp_path / "dinomaly.onnx"
    pt_heatmaps = tmp_path / "pt_heatmaps"
    onnx_heatmaps = tmp_path / "onnx_heatmaps"

    train_main(
        [
            "--dataset",
            "mvtec",
            "--data-root",
            str(data_root),
            "--categories",
            "bottle",
            "--cal-fraction",
            "0.5",
            "--iters",
            "2",
            "--batch-size",
            "2",
            "--decoder-depth",
            "2",
            "--device",
            "cpu",
            "--no-pretrained",
            "--out",
            str(ckpt),
        ]
    )
    assert ckpt.exists()

    calibrate_main(
        [
            "--checkpoint",
            str(ckpt),
            "--dataset",
            "mvtec",
            "--data-root",
            str(data_root),
            "--categories",
            "bottle",
            "--cal-fraction",
            "0.5",
            "--alpha",
            "0.2",
            "--device",
            "cpu",
            "--no-pretrained",
            "--out",
            str(conf),
        ]
    )
    assert conf.exists()

    bench_main(
        [
            "--checkpoint",
            str(ckpt),
            "--dataset",
            "mvtec",
            "--data-root",
            str(data_root),
            "--categories",
            "bottle",
            "--conformal",
            str(conf),
            "--device",
            "cpu",
            "--no-pretrained",
            "--no-pro",
            "--out-json",
            str(out_json),
        ]
    )
    payload = json.loads(out_json.read_text())
    assert "overall" in payload
    assert "conformal" in payload

    inspect_main(
        [
            "--checkpoint",
            str(ckpt),
            "--input-dir",
            str(data_root / "bottle" / "test" / "broken"),
            "--conformal",
            str(conf),
            "--heatmap-dir",
            str(pt_heatmaps),
            "--device",
            "cpu",
            "--no-pretrained",
        ]
    )
    assert len(list(pt_heatmaps.glob("*_heatmap.png"))) == 1

    export_main(
        [
            "--checkpoint",
            str(ckpt),
            "--onnx-out",
            str(onnx_out),
            "--precision",
            "fp32",
            "--device",
            "cpu",
            "--no-pretrained",
        ]
    )
    assert onnx_out.exists()

    inspect_main(
        [
            "--backend",
            "onnx",
            "--checkpoint",
            str(onnx_out),
            "--input-dir",
            str(data_root / "bottle" / "test" / "broken"),
            "--heatmap-dir",
            str(onnx_heatmaps),
        ]
    )
    assert len(list(onnx_heatmaps.glob("*_heatmap.png"))) == 1
