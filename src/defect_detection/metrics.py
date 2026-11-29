from __future__ import annotations

import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score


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


def compute_f1_max(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    prec, rec, thresh = precision_recall_curve(y, s)
    denom = prec + rec
    f1 = np.zeros_like(denom)
    np.divide(2.0 * prec * rec, denom, out=f1, where=denom > 0)
    best = int(np.argmax(f1))
    best_thresh = float(thresh[min(best, len(thresh) - 1)]) if len(thresh) > 0 else 0.0
    return float(f1[best]), best_thresh


def compute_aupro(
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    max_fpr: float = 0.30,
    num_thresholds: int = 200,
) -> float:
    gt = (np.asarray(masks) > 0).astype(np.uint8)
    amaps = np.asarray(anomaly_maps, dtype=np.float32)
    if gt.shape != amaps.shape:
        raise ValueError(f"Mask shape {gt.shape} does not match map shape {amaps.shape}")
    if int(gt.sum()) == 0:
        return float("nan")

    bg_mask = gt == 0
    total_bg = int(bg_mask.sum())
    if total_bg == 0:
        return float("nan")

    region_slices: list[tuple[int, np.ndarray]] = []
    for i in range(gt.shape[0]):
        if int(gt[i].sum()) == 0:
            continue
        comp_map, n_comp = connected_components(gt[i])
        for c in range(1, n_comp + 1):
            region_slices.append((i, comp_map == c))

    if not region_slices:
        return float("nan")

    min_val = float(amaps.min())
    max_val = float(amaps.max())
    if max_val <= min_val:
        return 0.0

    thresholds = np.linspace(max_val, min_val, num_thresholds, dtype=np.float32)
    fprs = np.empty((num_thresholds,), dtype=np.float64)
    pros = np.empty((num_thresholds,), dtype=np.float64)

    for idx, th in enumerate(thresholds):
        binary = amaps >= th
        fp = int(np.logical_and(binary, bg_mask).sum())
        fprs[idx] = float(fp) / float(total_bg)
        overlaps = [
            float(binary[img_i][rmask].sum()) / float(rmask.sum()) for img_i, rmask in region_slices
        ]
        pros[idx] = float(np.mean(overlaps))

    valid = fprs <= max_fpr
    if not np.any(valid):
        return 0.0

    x = fprs[valid]
    y = pros[valid]
    if x[-1] < max_fpr and idx_after_valid(valid, len(fprs)) is not None:
        nxt = int(np.where(~valid)[0][0])
        x0, y0 = x[-1], y[-1]
        x1, y1 = fprs[nxt], pros[nxt]
        y_edge = y0 + (y1 - y0) * ((max_fpr - x0) / max(x1 - x0, 1e-12))
        x = np.append(x, max_fpr)
        y = np.append(y, y_edge)

    order = np.argsort(x)
    return float(auc(x[order], y[order]) / max_fpr)


def idx_after_valid(valid: np.ndarray, length: int) -> int | None:
    inv = np.where(~valid)[0]
    if inv.size == 0 or int(inv[0]) >= length:
        return None
    return int(inv[0])


def evaluate_anomaly_predictions(
    labels: np.ndarray,
    scores: np.ndarray,
    masks: np.ndarray | None = None,
    anomaly_maps: np.ndarray | None = None,
    compute_pro: bool = True,
) -> dict[str, float]:
    img_auroc = compute_image_auroc(labels, scores)
    f1_max, f1_thresh = compute_f1_max(labels, scores)
    result: dict[str, float] = {
        "image_auroc": round(img_auroc, 4),
        "f1_max": round(f1_max, 4),
        "f1_threshold": round(f1_thresh, 4),
    }
    if masks is not None and anomaly_maps is not None:
        result["pixel_auroc"] = round(compute_pixel_auroc(masks, anomaly_maps), 4)
        if compute_pro:
            result["aupro_030"] = round(compute_aupro(masks, anomaly_maps, max_fpr=0.30), 4)
    return result
