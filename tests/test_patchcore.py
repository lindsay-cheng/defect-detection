from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from defect_detection.anomaly import (
    AnomalyConformalGuard,
    PatchCoreConfig,
    PatchCoreModel,
    PatchFeatureExtractor,
    calibrate_split_conformal,
    greedy_coreset_indices,
    preprocess_bgr_image,
)


def test_patch_feature_extractor_shapes_and_dtypes() -> None:
    x = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    ext_r18 = PatchFeatureExtractor("resnet18", pretrained=False)
    y_r18 = ext_r18(x)
    assert y_r18.shape == (2, 384, 28, 28)
    assert y_r18.dtype == torch.float32
    assert torch.isfinite(y_r18).all()

    ext_wrn = PatchFeatureExtractor("wide_resnet50_2", pretrained=False)
    y_wrn = ext_wrn(x)
    assert y_wrn.shape == (2, 1024, 28, 28)
    assert y_wrn.dtype == torch.float32
    assert torch.isfinite(y_wrn).all()

    if torch.backends.mps.is_available():
        ext_mps = PatchFeatureExtractor("wide_resnet50_2", pretrained=False).to("mps")
        y_mps = ext_mps(x.to("mps"))
        assert y_mps.shape == (2, 1024, 28, 28)
        assert y_mps.device.type == "mps"
        assert torch.isfinite(y_mps).all()


def test_greedy_coreset_deterministic_and_unique() -> None:
    rng = np.random.default_rng(7)
    feats = rng.standard_normal((500, 64)).astype(np.float32)
    idx_a = greedy_coreset_indices(feats, ratio=0.10, projection_dim=32, seed=42)
    idx_b = greedy_coreset_indices(feats, ratio=0.10, projection_dim=32, seed=42)
    assert np.array_equal(idx_a, idx_b)
    assert idx_a.shape == (50,)
    assert np.unique(idx_a).size == 50


def test_patchcore_fit_score_and_npz_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    base = np.full((224, 224, 3), 120, dtype=np.uint8)
    train_imgs = []
    for _ in range(4):
        noise = rng.integers(-3, 4, size=(224, 224, 3), dtype=np.int16)
        img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        train_imgs.append(preprocess_bgr_image(img, center_crop=False))
    train_batch = np.stack(train_imgs, axis=0)

    anomalous = base.copy()
    anomalous[80:144, 80:144] = np.array([250, 10, 10], dtype=np.uint8)
    anom_tensor = preprocess_bgr_image(anomalous, center_crop=False)[None, ...]

    cfg = PatchCoreConfig(
        backbone_name="resnet18",
        coreset_ratio=0.25,
        num_neighbors=5,
        projection_dim=64,
        gaussian_sigma=2.0,
        score_top_m=10,
    )
    model = PatchCoreModel(config=cfg, pretrained=False, device="cpu")
    bank_size = model.fit_from_tensors(train_batch, batch_size=2)
    assert bank_size == int(round(4 * 28 * 28 * 0.25))

    normal_scores, normal_maps = model.predict_tensors(train_batch[:1], compute_maps=True)
    anom_scores, anom_maps = model.predict_tensors(anom_tensor, compute_maps=True)
    assert normal_maps is not None and anom_maps is not None
    assert normal_maps.shape == (1, 224, 224)
    assert anom_maps.shape == (1, 224, 224)
    assert float(anom_scores[0]) > float(normal_scores[0])

    save_path = tmp_path / "bank.npz"
    model.save(save_path)
    reloaded = PatchCoreModel.load(save_path, pretrained=False, device="cpu")
    reloaded.extractor.load_state_dict(model.extractor.state_dict())
    assert reloaded.memory_bank is not None and model.memory_bank is not None
    assert np.array_equal(reloaded.memory_bank, model.memory_bank)
    assert reloaded.patch_grid_shape == model.patch_grid_shape
    assert reloaded.config.score_top_m == 10
    reloaded_scores, _ = reloaded.predict_tensors(anom_tensor, compute_maps=False)
    assert pytest.approx(float(reloaded_scores[0]), abs=1e-5) == float(anom_scores[0])


def test_split_conformal_calibration_and_json_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    cal_scores = rng.uniform(0.0, 1.0, size=99)
    res = calibrate_split_conformal(cal_scores, alpha=0.10)
    assert res.n_cal == 99
    assert pytest.approx(res.quantile_level, abs=1e-6) == 90.0 / 99.0
    assert res.empirical_cal_coverage >= 0.90

    test_scores = rng.uniform(0.0, 1.0, size=5000)
    guard = AnomalyConformalGuard.from_calibration(res)
    false_alarm_rate = float(np.mean([guard.is_anomalous(float(s)) for s in test_scores]))
    assert false_alarm_rate <= 0.14

    json_path = tmp_path / "anomaly_conformal.json"
    guard.save_json(json_path)
    loaded = AnomalyConformalGuard.from_json(json_path)
    assert loaded is not None
    assert pytest.approx(loaded.tau, abs=1e-9) == guard.tau
    assert loaded.verdict(guard.tau + 1e-3) == "anomalous"
    assert loaded.verdict(guard.tau) == "normal"
