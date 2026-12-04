from __future__ import annotations

import math

import numpy as np


def calibrate_threshold(normal_scores: np.ndarray, alpha: float = 0.05) -> float:
    scores = np.asarray(normal_scores, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        raise ValueError("normal_scores must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    n = int(scores.size)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(np.sort(scores)[max(0, k - 1)])


def calibrate_per_class(
    scores_by_category: dict[str, np.ndarray],
    alpha: float = 0.05,
) -> tuple[dict[str, float], float]:
    per_cat = {
        cat: calibrate_threshold(scores_by_category[cat], alpha=alpha)
        for cat in sorted(scores_by_category)
    }
    all_scores = np.concatenate(
        [np.asarray(scores_by_category[cat], dtype=np.float64).reshape(-1) for cat in per_cat],
        axis=0,
    )
    pooled_tau = calibrate_threshold(all_scores, alpha=alpha)
    return per_cat, pooled_tau


def evaluate_thresholds(
    labels: np.ndarray,
    scores: np.ndarray,
    thresholds: float | dict[str, float],
    categories: list[str] | None = None,
    fallback_tau: float = float("inf"),
) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if isinstance(thresholds, dict):
        if categories is None:
            raise ValueError("categories required for per-class thresholds")
        preds = np.array(
            [
                float(sc) > thresholds.get(cat, fallback_tau)
                for sc, cat in zip(s, categories, strict=True)
            ],
            dtype=np.int32,
        )
    else:
        preds = (s > float(thresholds)).astype(np.int32)

    normal_mask = y == 0
    defect_mask = y == 1
    far = float(np.mean(preds[normal_mask])) if np.any(normal_mask) else float("nan")
    recall = float(np.mean(preds[defect_mask])) if np.any(defect_mask) else float("nan")
    return {
        "normal_far": round(far, 4),
        "defect_recall": round(recall, 4),
        "n_normal": int(normal_mask.sum()),
        "n_defect": int(defect_mask.sum()),
    }
