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
    quantile_level: float
    tau: float
    nominal_coverage: float
    empirical_cal_coverage: float
    beta_coverage_ci95_low: float
    beta_coverage_ci95_high: float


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
    q_level = min(1.0, float(k) / float(n))
    sorted_scores = np.sort(scores)
    tau = float(sorted_scores[min(n - 1, max(0, k - 1))])
    emp_cov = float(np.mean(scores <= tau))

    l_idx = min(n, k)
    a_param = float(l_idx)
    b_param = float(max(1, n + 1 - l_idx))
    ci_low = float(beta.ppf(0.025, a_param, b_param)) if l_idx < n else 1.0
    ci_high = float(beta.ppf(0.975, a_param, b_param)) if l_idx < n else 1.0

    return ConformalCalibrationResult(
        alpha=float(alpha),
        n_cal=n,
        quantile_level=q_level,
        tau=tau,
        nominal_coverage=float(1.0 - alpha),
        empirical_cal_coverage=emp_cov,
        beta_coverage_ci95_low=ci_low,
        beta_coverage_ci95_high=ci_high,
    )


class AnomalyConformalGuard:
    def __init__(self, tau: float, alpha: float = 0.10, n_cal: int = 0) -> None:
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
        payload = {"tau": self.tau, "alpha": self.alpha, "n_cal": self.n_cal}
        if extra:
            payload.update(extra)
        out.write_text(json.dumps(payload, indent=2))
        return out

    @classmethod
    def from_calibration(cls, result: ConformalCalibrationResult) -> AnomalyConformalGuard:
        return cls(tau=result.tau, alpha=result.alpha, n_cal=result.n_cal)

    @classmethod
    def from_json(cls, path: str | Path) -> AnomalyConformalGuard | None:
        p = Path(path)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text())
            tau = float(data["tau"])
            alpha = float(data.get("alpha", 0.10))
            n_cal = int(data.get("n_cal", 0))
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
            return None
        if not math.isfinite(tau) or tau < 0.0:
            return None
        return cls(tau=tau, alpha=alpha, n_cal=n_cal)

    def to_dict(self) -> dict:
        return asdict(
            ConformalCalibrationResult(
                alpha=self.alpha,
                n_cal=self.n_cal,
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
