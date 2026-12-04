from __future__ import annotations

import numpy as np

from defect_detection.metrics import evaluate_anomaly_predictions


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
