from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from defect_detection.conformal import (
    AnomalyConformalGuard,
    MondrianConformalGuard,
    calibrate_split_conformal,
    evaluate_conformal_guard,
    min_samples_for_alpha,
)


def test_split_conformal_feasibility_and_pooled_roundtrip(tmp_path: Path) -> None:
    assert min_samples_for_alpha(0.05) == 19
    assert min_samples_for_alpha(0.01) == 99

    too_small = calibrate_split_conformal(np.linspace(0.0, 1.0, 12), alpha=0.05)
    assert not too_small.feasible
    assert math.isinf(too_small.tau)

    rng = np.random.default_rng(7)
    cal = rng.uniform(0.0, 1.0, size=99)
    res = calibrate_split_conformal(cal, alpha=0.10)
    assert res.feasible
    assert pytest.approx(res.quantile_level, abs=1e-6) == 90.0 / 99.0

    guard = AnomalyConformalGuard.from_calibration(res)
    p = tmp_path / "pooled.json"
    guard.save_json(p)
    loaded = AnomalyConformalGuard.from_json(p)
    assert loaded is not None
    assert pytest.approx(loaded.tau, abs=1e-9) == guard.tau


def test_mondrian_conformal_handles_per_category_scale_differences(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    cal_by_cat = {
        "cat_a": rng.uniform(0.0, 1.0, size=40),
        "cat_b": rng.uniform(5.0, 6.0, size=40),
    }
    guard, per_res, _ = MondrianConformalGuard.fit(cal_by_cat, alpha=0.10)
    assert per_res["cat_a"].feasible
    assert per_res["cat_b"].feasible
    assert guard.guard_for("cat_a").tau < 1.5
    assert guard.guard_for("cat_b").tau > 5.0

    path = tmp_path / "mondrian.json"
    guard.save_json(path)
    loaded = MondrianConformalGuard.from_json(path)

    test_labels = np.array([0, 1, 0, 1], dtype=np.int32)
    test_scores = np.array([0.4, 1.8, 5.2, 6.9], dtype=np.float64)
    test_cats = ["cat_a", "cat_a", "cat_b", "cat_b"]
    eval_res = evaluate_conformal_guard(loaded, test_labels, test_scores, categories=test_cats)
    assert eval_res["normal_far"] == 0.0
    assert eval_res["defect_recall"] == 1.0
