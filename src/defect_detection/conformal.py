from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.stats import beta


@dataclass(frozen=True)
class ConformalCalibrationResult:
    alpha: float
    n_cal: int
    feasible: bool
    quantile_level: float
    tau: float
    nominal_coverage: float
    empirical_cal_coverage: float
    beta_coverage_ci95_low: float
    beta_coverage_ci95_high: float


def min_samples_for_alpha(alpha: float) -> int:
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    return int(math.ceil(1.0 / alpha)) - 1


def calibrate_split_conformal(
    normal_calibration_scores: np.ndarray,
    alpha: float = 0.10,
) -> ConformalCalibrationResult:
    scores = np.asarray(normal_calibration_scores, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        raise ValueError("normal_calibration_scores must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    n = int(scores.size)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    feasible = k <= n
    q_level = float(k) / float(n)
    sorted_scores = np.sort(scores)
    if feasible:
        tau = float(sorted_scores[max(0, k - 1)])
        emp_cov = float(np.mean(scores <= tau))
        a_param = float(k)
        b_param = float(max(1, n + 1 - k))
        ci_low = float(beta.ppf(0.025, a_param, b_param)) if k < n else 1.0
        ci_high = float(beta.ppf(0.975, a_param, b_param)) if k < n else 1.0
    else:
        tau = float("inf")
        emp_cov = 1.0
        ci_low = 1.0
        ci_high = 1.0

    return ConformalCalibrationResult(
        alpha=float(alpha),
        n_cal=n,
        feasible=feasible,
        quantile_level=min(1.0, q_level),
        tau=tau,
        nominal_coverage=float(1.0 - alpha),
        empirical_cal_coverage=emp_cov,
        beta_coverage_ci95_low=ci_low,
        beta_coverage_ci95_high=ci_high,
    )


class AnomalyConformalGuard:
    def __init__(
        self,
        tau: float,
        alpha: float = 0.10,
        n_cal: int = 0,
    ) -> None:
        self.tau = float(tau)
        self.alpha = float(alpha)
        self.n_cal = int(n_cal)

    def is_anomalous(self, anomaly_score: float) -> bool:
        return float(anomaly_score) > self.tau

    def verdict(self, anomaly_score: float) -> str:
        return "anomalous" if self.is_anomalous(anomaly_score) else "normal"

    def save_json(self, path: str | Path, extra: dict | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "mode": "pooled",
            "tau": self.tau if math.isfinite(self.tau) else "inf",
            "alpha": self.alpha,
            "n_cal": self.n_cal,
        }
        if extra:
            payload.update(extra)
        out.write_text(json.dumps(payload, indent=2))
        return out

    @classmethod
    def from_calibration(
        cls,
        result: ConformalCalibrationResult,
    ) -> AnomalyConformalGuard:
        return cls(
            tau=result.tau,
            alpha=result.alpha,
            n_cal=result.n_cal,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> AnomalyConformalGuard | None:
        p = Path(path)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text())
            raw_tau = data["tau"]
            tau = float("inf") if raw_tau == "inf" else float(raw_tau)
            alpha = float(data.get("alpha", 0.10))
            n_cal = int(data.get("n_cal", 0))
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
            return None
        if math.isnan(tau) or tau < 0.0:
            return None
        return cls(tau=tau, alpha=alpha, n_cal=n_cal)

    def to_dict(self) -> dict:
        return asdict(
            ConformalCalibrationResult(
                alpha=self.alpha,
                n_cal=self.n_cal,
                feasible=math.isfinite(self.tau),
                quantile_level=min(
                    1.0, math.ceil((self.n_cal + 1) * (1.0 - self.alpha)) / max(1, self.n_cal)
                ),
                tau=self.tau,
                nominal_coverage=1.0 - self.alpha,
                empirical_cal_coverage=1.0 - self.alpha,
                beta_coverage_ci95_low=0.0,
                beta_coverage_ci95_high=1.0,
            )
        )


class MondrianConformalGuard:
    def __init__(
        self,
        per_category: dict[str, AnomalyConformalGuard],
        pooled_fallback: AnomalyConformalGuard,
        alpha: float = 0.10,
    ) -> None:
        self.per_category = per_category
        self.pooled_fallback = pooled_fallback
        self.alpha = float(alpha)

    def guard_for(self, category: str | None) -> AnomalyConformalGuard:
        if category is not None and category in self.per_category:
            return self.per_category[category]
        return self.pooled_fallback

    def is_anomalous(self, anomaly_score: float, category: str | None = None) -> bool:
        return self.guard_for(category).is_anomalous(anomaly_score)

    def verdict(self, anomaly_score: float, category: str | None = None) -> str:
        return self.guard_for(category).verdict(anomaly_score)

    @classmethod
    def fit(
        cls,
        scores_by_category: dict[str, np.ndarray],
        alpha: float = 0.10,
    ) -> tuple[
        MondrianConformalGuard, dict[str, ConformalCalibrationResult], ConformalCalibrationResult
    ]:
        per_cat_guards: dict[str, AnomalyConformalGuard] = {}
        per_cat_results: dict[str, ConformalCalibrationResult] = {}
        all_scores = []
        for cat in sorted(scores_by_category):
            arr = np.asarray(scores_by_category[cat], dtype=np.float64).reshape(-1)
            res = calibrate_split_conformal(arr, alpha=alpha)
            per_cat_results[cat] = res
            per_cat_guards[cat] = AnomalyConformalGuard.from_calibration(res)
            all_scores.append(arr)
        concat_scores = np.concatenate(all_scores, axis=0)
        pooled_res = calibrate_split_conformal(concat_scores, alpha=alpha)
        pooled_guard = AnomalyConformalGuard.from_calibration(pooled_res)
        return cls(per_cat_guards, pooled_guard, alpha=alpha), per_cat_results, pooled_res

    def save_json(self, path: str | Path, extra: dict | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pooled_obj: dict[str, object] = {
            "tau": self.pooled_fallback.tau if math.isfinite(self.pooled_fallback.tau) else "inf",
            "n_cal": self.pooled_fallback.n_cal,
        }
        per_cat_obj: dict[str, dict[str, object]] = {}
        for cat, g in sorted(self.per_category.items()):
            per_cat_obj[cat] = {
                "tau": g.tau if math.isfinite(g.tau) else "inf",
                "n_cal": g.n_cal,
            }
        payload: dict[str, object] = {
            "mode": "mondrian",
            "alpha": self.alpha,
            "pooled": pooled_obj,
            "per_category": per_cat_obj,
        }
        if extra:
            payload.update(extra)
        out.write_text(json.dumps(payload, indent=2))
        return out

    @classmethod
    def from_json(cls, path: str | Path) -> MondrianConformalGuard:
        data = json.loads(Path(path).read_text())
        alpha = float(data["alpha"])
        p_raw = data["pooled"]["tau"]
        pooled = AnomalyConformalGuard(
            tau=float("inf") if p_raw == "inf" else float(p_raw),
            alpha=alpha,
            n_cal=int(data["pooled"]["n_cal"]),
        )
        per_cat: dict[str, AnomalyConformalGuard] = {}
        for cat, info in data["per_category"].items():
            t_raw = info["tau"]
            per_cat[cat] = AnomalyConformalGuard(
                tau=float("inf") if t_raw == "inf" else float(t_raw),
                alpha=alpha,
                n_cal=int(info["n_cal"]),
            )
        return cls(per_category=per_cat, pooled_fallback=pooled, alpha=alpha)


def evaluate_conformal_guard(
    guard: AnomalyConformalGuard | MondrianConformalGuard,
    labels: np.ndarray,
    scores: np.ndarray,
    categories: list[str] | None = None,
) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if isinstance(guard, MondrianConformalGuard):
        if categories is None:
            raise ValueError("categories required for MondrianConformalGuard")
        preds = np.array(
            [guard.is_anomalous(float(sc), cat) for sc, cat in zip(s, categories, strict=True)],
            dtype=np.int32,
        )
    else:
        preds = np.array([guard.is_anomalous(float(sc)) for sc in s], dtype=np.int32)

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
