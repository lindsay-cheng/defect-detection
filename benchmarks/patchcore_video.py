from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from defect_detection.anomaly import CoreMLFeatureExtractor, TwoStageAnomalyInspector
from defect_detection.config import resolve_model_path
from defect_detection.constants import DEFAULT_CONF_THRESHOLD
from defect_detection.inference.engine import InferenceEngine
from defect_detection.inspection.inspector import Inspector


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=Path("assets/video5.mov"))
    parser.add_argument("--yolo-model", type=str, default="auto")
    parser.add_argument(
        "--bank", type=Path, default=Path("benchmarks/patchcore_models/kirkland_r18_r10_top50.npz")
    )
    parser.add_argument(
        "--conformal",
        type=Path,
        default=Path("benchmarks/results/patchcore_kirkland_conformal.json"),
    )
    parser.add_argument(
        "--coreml-backbone",
        type=Path,
        default=Path("benchmarks/patchcore_models/resnet18_fp16.mlpackage"),
    )
    parser.add_argument(
        "--out-json", type=Path, default=Path("benchmarks/results/patchcore_video5_replay.json")
    )
    args = parser.parse_args()

    resolved_yolo = resolve_model_path(args.yolo_model)
    assert resolved_yolo is not None
    engine = InferenceEngine(resolved_yolo, conf_threshold=DEFAULT_CONF_THRESHOLD)
    inspector = Inspector(centerline_tolerance=15)

    ext = CoreMLFeatureExtractor(args.coreml_backbone) if args.coreml_backbone.exists() else None
    two_stage = TwoStageAnomalyInspector.from_artifacts(
        args.bank,
        args.conformal,
        device="cpu",
        external_extractor=ext,
    )

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    frame_count = 0
    stage1_ms = []
    stage2_ms = []
    crossings = []

    t_start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_count += 1
        t0 = time.perf_counter()
        detections = engine.track(frame)
        res = inspector.process(detections, frame.shape[1])
        stage1_ms.append((time.perf_counter() - t0) * 1000.0)

        for det in res.counted:
            t1 = time.perf_counter()
            decision = two_stage.score_detection(
                frame,
                det["bbox"],
                track_id=det.get("track_id"),
                render_heatmap=True,
            )
            dt2 = (time.perf_counter() - t1) * 1000.0
            stage2_ms.append(dt2)
            if decision is not None:
                crossings.append(
                    {
                        "frame": frame_count,
                        "track_id": decision.track_id,
                        "display_id": det.get("display_id"),
                        "v1_yolo_label": det.get("defect_type"),
                        "patchcore_score": round(decision.anomaly_score, 4),
                        "patchcore_verdict": decision.verdict,
                        "stage2_ms": round(dt2, 2),
                    }
                )

    total_sec = time.perf_counter() - t_start
    cap.release()

    payload = {
        "video": str(args.video),
        "frames": frame_count,
        "total_sec": round(total_sec, 2),
        "end_to_end_fps": round(frame_count / max(total_sec, 1e-6), 1),
        "stage1_p50_ms": round(float(np.percentile(stage1_ms, 50)), 2),
        "stage1_p95_ms": round(float(np.percentile(stage1_ms, 95)), 2),
        "stage2_calls": len(stage2_ms),
        "stage2_mean_ms": round(float(np.mean(stage2_ms)), 2) if stage2_ms else 0.0,
        "conformal_tau": round(two_stage.guard.tau, 4),
        "crossings": crossings,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
