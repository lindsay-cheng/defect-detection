from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def compute_pixel_auroc(masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    y = (np.asarray(masks) > 0).astype(np.uint8).reshape(-1)
    s = np.asarray(anomaly_maps, dtype=np.float32).reshape(-1)
    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def evaluate_anomaly_predictions(
    labels: np.ndarray,
    scores: np.ndarray,
    masks: np.ndarray | None = None,
    anomaly_maps: np.ndarray | None = None,
) -> dict[str, float]:
    result: dict[str, float] = {
        "image_auroc": round(compute_image_auroc(labels, scores), 4),
    }
    if masks is not None and anomaly_maps is not None:
        result["pixel_auroc"] = round(compute_pixel_auroc(masks, anomaly_maps), 4)
    return result
