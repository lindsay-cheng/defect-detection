from __future__ import annotations

from pathlib import Path

import numpy as np

from defect_detection.datasets import preprocess_bgr_image
from defect_detection.metrics import evaluate_anomaly_predictions
from defect_detection.models import PatchCoreConfig, PatchCoreModel, stratified_coreset_indices


def test_metrics_image_pixel_and_aupro() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int32)
    scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)
    masks = np.zeros((4, 32, 32), dtype=np.uint8)
    masks[2, 8:16, 8:16] = 1
    masks[3, 12:20, 12:20] = 1
    amaps = np.full((4, 32, 32), 0.1, dtype=np.float32)
    amaps[2, 8:16, 8:16] = 0.9
    amaps[3, 12:20, 12:20] = 0.95

    res = evaluate_anomaly_predictions(labels, scores, masks, amaps, compute_pro=True)
    assert res["image_auroc"] == 1.0
    assert res["pixel_auroc"] == 1.0
    assert res["f1_max"] == 1.0
    assert res["aupro_030"] >= 0.95


def test_patchcore_stratified_coreset_and_external_extractor(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    feats_by_cat = {
        "a": rng.standard_normal((120, 32)).astype(np.float32),
        "b": rng.standard_normal((240, 32)).astype(np.float32),
    }
    merged = stratified_coreset_indices(
        feats_by_cat, max_total=60, per_class_pre_subsample=80, projection_dim=16, seed=42
    )
    assert merged.shape == (60, 32)
    assert np.isfinite(merged).all()

    base = np.full((224, 224, 3), 120, dtype=np.uint8)
    imgs = [
        preprocess_bgr_image(base, resize_size=224, image_size=224, center_crop=False)
        for _ in range(3)
    ]
    batch = np.stack(imgs, axis=0)
    cfg = PatchCoreConfig(
        backbone_name="resnet18",
        resize_size=224,
        image_size=224,
        center_crop=False,
        coreset_ratio=0.10,
        projection_dim=32,
        gaussian_sigma=1.0,
    )
    model = PatchCoreModel(config=cfg, pretrained=False, device="cpu")
    model.fit_from_tensors(batch, batch_size=2)
    save_path = tmp_path / "pc.npz"
    model.save(save_path)

    calls = 0

    def _stub_ext(x: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.zeros((x.shape[0], 384, 28, 28), dtype=np.float32)

    loaded = PatchCoreModel.load(
        save_path, pretrained=True, device="cpu", external_extractor=_stub_ext
    )
    assert loaded.extractor is None
    scores, _ = loaded.predict_tensors(batch[:1], compute_maps=False)
    assert calls == 1
    assert scores.shape == (1,)
