from __future__ import annotations

from pathlib import Path

import numpy as np

from defect_detection.anomaly import (
    AnomalyConformalGuard,
    PatchCoreConfig,
    PatchCoreModel,
    TwoStageAnomalyInspector,
    crop_bbox_padded,
    overlay_anomaly_heatmap,
    preprocess_bgr_image,
)
from defect_detection.config import DetectorConfig
from defect_detection.inspection.pipeline import DetectionPipeline


def test_crop_bbox_padded_clamps_to_frame_bounds() -> None:
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    crop = crop_bbox_padded(frame, (0, 0, 50, 40), pad_frac=0.10)
    assert crop is not None
    assert crop.shape == (44, 55, 3)

    tiny = crop_bbox_padded(frame, (0, 0, 4, 4), pad_frac=0.0)
    assert tiny is None


def test_two_stage_inspector_scores_caches_and_renders_heatmap() -> None:
    rng = np.random.default_rng(7)
    base = np.full((224, 224, 3), 128, dtype=np.uint8)
    train_tensors = []
    for _ in range(3):
        noise = rng.integers(-2, 3, size=(224, 224, 3), dtype=np.int16)
        img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        train_tensors.append(preprocess_bgr_image(img, center_crop=False))

    cfg = PatchCoreConfig(
        backbone_name="resnet18",
        coreset_ratio=0.25,
        num_neighbors=5,
        projection_dim=64,
        gaussian_sigma=2.0,
    )
    model = PatchCoreModel(config=cfg, pretrained=False, device="cpu")
    model.fit_from_tensors(np.stack(train_tensors, axis=0), batch_size=2)

    normal_score = model.predict_bgr(base, center_crop=False, compute_map=False).image_score
    guard = AnomalyConformalGuard(tau=normal_score + 0.05, alpha=0.10, n_cal=50)
    inspector = TwoStageAnomalyInspector(model, guard)

    frame_normal = np.full((300, 300, 3), 128, dtype=np.uint8)
    d1 = inspector.score_detection(
        frame_normal, (40, 40, 200, 200), track_id=1, render_heatmap=True
    )
    assert d1 is not None
    assert d1.verdict == "normal"
    assert d1.heatmap_bgr is not None
    assert d1.heatmap_bgr.ndim == 3

    frame_anom = frame_normal.copy()
    frame_anom[100:180, 100:180] = np.array([255, 0, 0], dtype=np.uint8)
    cached = inspector.score_detection(frame_anom, (40, 40, 200, 200), track_id=1)
    assert cached is d1

    d2 = inspector.score_detection(frame_anom, (40, 40, 200, 200), track_id=2, render_heatmap=True)
    assert d2 is not None
    assert d2.anomaly_score > d1.anomaly_score

    overlay = overlay_anomaly_heatmap(base, np.linspace(0, 1, 224 * 224).reshape(224, 224))
    assert overlay.shape == base.shape
    assert overlay.dtype == np.uint8

    inspector.reset()
    assert len(inspector.scored_tracks) == 0


def test_pipeline_optional_stage2_patchcore_logs_open_set_anomaly(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    base = np.full((224, 224, 3), 120, dtype=np.uint8)
    train_tensors = []
    for _ in range(3):
        noise = rng.integers(-2, 3, size=(224, 224, 3), dtype=np.int16)
        img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        train_tensors.append(preprocess_bgr_image(img, center_crop=False))

    cfg_pc = PatchCoreConfig(
        backbone_name="resnet18",
        coreset_ratio=0.25,
        num_neighbors=5,
        projection_dim=64,
        gaussian_sigma=2.0,
    )
    model = PatchCoreModel(config=cfg_pc, pretrained=False, device="cpu")
    model.fit_from_tensors(np.stack(train_tensors, axis=0), batch_size=2)
    bank_path = tmp_path / "bank.npz"
    model.save(bank_path)

    guard = AnomalyConformalGuard(tau=0.0, alpha=0.10, n_cal=50)
    conformal_path = tmp_path / "conformal.json"
    guard.save_json(conformal_path)

    class _StubEngine:
        def __init__(self) -> None:
            self.calls = 0

        def track(self, _frame: np.ndarray):
            self.calls += 1
            return [
                {
                    "track_id": 7,
                    "bbox": (250, 100, 100, 100),
                    "confidence": 0.99,
                    "defect_type": "good",
                }
            ]

        def reset(self) -> None:
            self.calls = 0

    det_cfg = DetectorConfig(
        model_path=None,
        db_path=str(tmp_path / "test.db"),
        save_images=True,
        images_dir=str(tmp_path / "imgs"),
        coverage_file=None,
        anomaly_bank=str(bank_path),
        anomaly_conformal=str(conformal_path),
        device="cpu",
    )
    pipeline = DetectionPipeline(det_cfg)
    pipeline.engine = _StubEngine()
    pipeline.start_session()

    frame = np.full((300, 600, 3), 120, dtype=np.uint8)
    frame[120:180, 270:330] = np.array([240, 10, 10], dtype=np.uint8)
    _ann, dets = pipeline.detect_frame(frame)
    assert dets[0]["anomaly_verdict"] == "anomalous"
    assert pipeline.get_stats()["anomalies"] == 1

    pipeline.start_session()
    assert pipeline.get_stats()["anomalies"] == 0
    pipeline.cleanup()
