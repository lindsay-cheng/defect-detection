from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from defect_detection.conformal import (
    AnomalyConformalGuard,
    MondrianConformalGuard,
    calibrate_split_conformal,
    detect_score_shift,
    evaluate_conformal_guard,
    min_samples_for_alpha,
    recalibrate_rolling_window,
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


def test_shift_detection_and_rolling_recalibration(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    cal = rng.normal(loc=0.10, scale=0.02, size=100)
    iid_stream = rng.normal(loc=0.10, scale=0.02, size=80)
    shifted_stream = rng.normal(loc=0.16, scale=0.02, size=80)

    res = calibrate_split_conformal(cal, alpha=0.05)
    guard = AnomalyConformalGuard.from_calibration(res, cal_scores=cal)
    p = tmp_path / "guard_with_scores.json"
    guard.save_json(p)
    reloaded = AnomalyConformalGuard.from_json(p)
    assert reloaded is not None

    iid_check = reloaded.check_shift(iid_stream, p_threshold=0.01)
    assert iid_check.shift_detected is False

    shift_check = detect_score_shift(cal, shifted_stream, tau=reloaded.tau, alpha=0.05)
    assert shift_check.shift_detected is True
    assert shift_check.empirical_exceedance_rate > 0.20

    recal_guard, recal_res = recalibrate_rolling_window(shifted_stream, alpha=0.05, window_size=60)
    assert recal_res.feasible is True
    assert recal_res.n_cal == 60
    fresh_shifted = rng.normal(loc=0.16, scale=0.02, size=200)
    new_far = float(np.mean([recal_guard.is_anomalous(float(s)) for s in fresh_shifted]))
    assert new_far < 0.12
