from __future__ import annotations

import math

import numpy as np

from defect_detection.conformal import (
    calibrate_per_class,
    calibrate_threshold,
    evaluate_thresholds,
)


def test_calibrate_threshold_feasibility_and_quantile() -> None:
    assert math.isinf(calibrate_threshold(np.linspace(0.0, 1.0, 12), alpha=0.05))
    cal = np.arange(1, 100, dtype=np.float64)
    assert calibrate_threshold(cal, alpha=0.10) == 90.0


def test_per_class_calibration_handles_scale_differences() -> None:
    rng = np.random.default_rng(11)
    cal_by_cat = {
        "cat_a": rng.uniform(0.0, 1.0, size=40),
        "cat_b": rng.uniform(5.0, 6.0, size=40),
    }
    per_cat, pooled = calibrate_per_class(cal_by_cat, alpha=0.10)
    assert per_cat["cat_a"] < 1.5
    assert per_cat["cat_b"] > 5.0

    labels = np.array([0, 1, 0, 1], dtype=np.int32)
    scores = np.array([0.4, 1.8, 5.2, 6.9], dtype=np.float64)
    cats = ["cat_a", "cat_a", "cat_b", "cat_b"]
    res = evaluate_thresholds(labels, scores, per_cat, categories=cats, fallback_tau=pooled)
    assert res["normal_far"] == 0.0
    assert res["defect_recall"] == 1.0
