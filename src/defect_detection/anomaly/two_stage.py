from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from defect_detection.anomaly.conformal import AnomalyConformalGuard
from defect_detection.anomaly.patchcore import PatchCoreModel


@dataclass(frozen=True)
class TwoStageDecision:
    track_id: int | None
    bbox: tuple[int, int, int, int]
    anomaly_score: float
    verdict: str
    heatmap_bgr: np.ndarray | None = None


def crop_bbox_padded(
    frame_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    pad_frac: float = 0.0,
) -> np.ndarray | None:
    x, y, w, h = bbox
    h_img, w_img = frame_bgr.shape[:2]
    px = int(round(w * pad_frac))
    py = int(round(h * pad_frac))
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(w_img, x + w + px)
    y2 = min(h_img, y + h + py)
    if x2 <= x1 + 8 or y2 <= y1 + 8:
        return None
    return frame_bgr[y1:y2, x1:x2]


def overlay_anomaly_heatmap(
    crop_bgr: np.ndarray,
    anomaly_map: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    resized = cv2.resize(
        anomaly_map.astype(np.float32),
        (crop_bgr.shape[1], crop_bgr.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    lo = float(resized.min())
    hi = float(resized.max())
    norm = (resized - lo) / max(hi - lo, 1e-6)
    colored = cv2.applyColorMap(np.clip(norm * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(crop_bgr, 1.0 - alpha, colored, alpha, 0.0)


class TwoStageAnomalyInspector:
    def __init__(
        self,
        patchcore: PatchCoreModel,
        guard: AnomalyConformalGuard,
        pad_frac: float = 0.0,
        external_extractor: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.patchcore = patchcore
        self.guard = guard
        self.pad_frac = pad_frac
        self.external_extractor = external_extractor
        self.scored_tracks: dict[int, TwoStageDecision] = {}

    def reset(self) -> None:
        self.scored_tracks.clear()

    def score_detection(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        track_id: int | None = None,
        render_heatmap: bool = False,
    ) -> TwoStageDecision | None:
        if track_id is not None and track_id in self.scored_tracks:
            return self.scored_tracks[track_id]
        crop = crop_bbox_padded(frame_bgr, bbox, pad_frac=self.pad_frac)
        if crop is None:
            return None
        pred = self.patchcore.predict_bgr(
            crop,
            center_crop=False,
            compute_map=render_heatmap,
            external_extractor=self.external_extractor,
        )
        verdict = self.guard.verdict(pred.image_score)
        heatmap = (
            overlay_anomaly_heatmap(crop, pred.anomaly_map)
            if render_heatmap and pred.anomaly_map.size > 0
            else None
        )
        decision = TwoStageDecision(
            track_id=track_id,
            bbox=bbox,
            anomaly_score=pred.image_score,
            verdict=verdict,
            heatmap_bgr=heatmap,
        )
        if track_id is not None:
            self.scored_tracks[track_id] = decision
        return decision

    @classmethod
    def from_artifacts(
        cls,
        bank_path: str | Path,
        conformal_path: str | Path,
        device: str | None = None,
        pad_frac: float = 0.0,
        external_extractor: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> TwoStageAnomalyInspector:
        model = PatchCoreModel.load(bank_path, pretrained=True, device=device)
        guard = AnomalyConformalGuard.from_json(conformal_path)
        if guard is None:
            raise ValueError(f"Invalid or missing conformal threshold file: {conformal_path}")
        return cls(model, guard, pad_frac=pad_frac, external_extractor=external_extractor)
