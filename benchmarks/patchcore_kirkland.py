from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
from ultralytics import YOLO

from defect_detection.anomaly import (
    AnomalyConformalGuard,
    PatchCoreConfig,
    PatchCoreModel,
    calibrate_split_conformal,
    preprocess_bgr_image,
)
from defect_detection.config import resolve_model_path


def _crop_bottle_bgr(
    model: YOLO,
    image_bgr: np.ndarray,
    pad_frac: float = 0.0,
) -> np.ndarray | None:
    results = model.predict(image_bgr, conf=0.15, verbose=False, imgsz=640)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return None
    boxes = results[0].boxes.xyxy.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()
    best = int(np.argmax(confs))
    x1, y1, x2, y2 = boxes[best]
    h_img, w_img = image_bgr.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    px = bw * pad_frac
    py = bh * pad_frac
    ix1 = max(0, int(round(x1 - px)))
    iy1 = max(0, int(round(y1 - py)))
    ix2 = min(w_img, int(round(x2 + px)))
    iy2 = min(h_img, int(round(y2 + py)))
    if ix2 <= ix1 + 8 or iy2 <= iy1 + 8:
        return None
    return image_bgr[iy1:iy2, ix1:ix2]


def _collect_cropped_class(
    yolo: YOLO,
    class_dir: Path,
    image_size: int = 224,
) -> tuple[np.ndarray, int, int]:
    paths = sorted(
        p for p in class_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    tensors = []
    skipped = 0
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            skipped += 1
            continue
        crop = _crop_bottle_bgr(yolo, img)
        if crop is None:
            skipped += 1
            continue
        tensors.append(
            preprocess_bgr_image(
                crop, resize_size=image_size, image_size=image_size, center_crop=False
            )
        )
    return np.stack(tensors, axis=0), len(paths), skipped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--yolo-model", type=str, default="auto")
    parser.add_argument(
        "--out-json", type=Path, default=Path("benchmarks/results/patchcore_kirkland_zeroshot.json")
    )
    parser.add_argument(
        "--conformal-out",
        type=Path,
        default=Path("benchmarks/results/patchcore_kirkland_conformal.json"),
    )
    parser.add_argument(
        "--models-dir", type=Path, default=Path("benchmarks/patchcore_models")
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    resolved_yolo = resolve_model_path(args.yolo_model)
    assert resolved_yolo is not None
    yolo = YOLO(resolved_yolo)

    good_x, good_total, good_skip = _collect_cropped_class(yolo, args.raw_dir / "good")
    defect_classes = ["no_cap", "no_label", "low_water"]
    defect_tensors: dict[str, np.ndarray] = {}
    crop_stats = {
        "good": {"total": good_total, "cropped": int(good_x.shape[0]), "skipped": good_skip}
    }
    for name in defect_classes:
        arr, tot, skip = _collect_cropped_class(yolo, args.raw_dir / name)
        defect_tensors[name] = arr
        crop_stats[name] = {"total": tot, "cropped": int(arr.shape[0]), "skipped": skip}

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(good_x.shape[0])
    n_good = int(good_x.shape[0])
    n_fit = int(round(n_good * 0.60))
    n_cal = int(round(n_good * 0.20))
    fit_x = good_x[perm[:n_fit]]
    cal_x = good_x[perm[n_fit : n_fit + n_cal]]
    test_good_x = good_x[perm[n_fit + n_cal :]]

    runs = []
    for backbone_name, ratio, top_m in [
        ("wide_resnet50_2", 0.10, 1),
        ("wide_resnet50_2", 0.10, 50),
        ("resnet18", 0.10, 1),
        ("resnet18", 0.10, 50),
    ]:
        cfg = PatchCoreConfig(
            backbone_name=backbone_name,
            resize_size=224,
            image_size=224,
            coreset_ratio=ratio,
            score_top_m=top_m,
            seed=args.seed,
        )
        model = PatchCoreModel(config=cfg, pretrained=True)
        bank_patches = model.fit_from_tensors(fit_x, batch_size=16)

        cal_scores, _ = model.predict_tensors(cal_x, batch_size=16, compute_maps=False)
        test_good_scores, _ = model.predict_tensors(test_good_x, batch_size=16, compute_maps=False)

        per_class = {}
        all_defect_scores = []
        for name in defect_classes:
            d_scores, _ = model.predict_tensors(
                defect_tensors[name], batch_size=16, compute_maps=False
            )
            all_defect_scores.append(d_scores)
            y_bin = np.concatenate(
                [
                    np.zeros(test_good_scores.shape[0], dtype=np.int32),
                    np.ones(d_scores.shape[0], dtype=np.int32),
                ]
            )
            s_bin = np.concatenate([test_good_scores, d_scores])
            per_class[name] = {
                "n_defect": int(d_scores.shape[0]),
                "image_auroc": round(float(roc_auc_score(y_bin, s_bin)), 4),
                "mean_score": round(float(np.mean(d_scores)), 4),
            }

        cat_defects = np.concatenate(all_defect_scores, axis=0)
        y_all = np.concatenate(
            [
                np.zeros(test_good_scores.shape[0], dtype=np.int32),
                np.ones(cat_defects.shape[0], dtype=np.int32),
            ]
        )
        s_all = np.concatenate([test_good_scores, cat_defects])
        overall_auroc = float(roc_auc_score(y_all, s_all))

        cal_res = calibrate_split_conformal(cal_scores, alpha=0.10)
        guard = AnomalyConformalGuard.from_calibration(cal_res)
        good_far = float(np.mean([guard.is_anomalous(float(s)) for s in test_good_scores]))
        overall_recall = float(np.mean([guard.is_anomalous(float(s)) for s in cat_defects]))
        per_class_recall = {}
        for name, d_scores in zip(defect_classes, all_defect_scores, strict=True):
            per_class_recall[name] = round(
                float(np.mean([guard.is_anomalous(float(s)) for s in d_scores])), 4
            )

        run_summary = {
            "backbone": backbone_name,
            "coreset_ratio": ratio,
            "score_top_m": top_m,
            "bank_patches": bank_patches,
            "n_fit_good": int(fit_x.shape[0]),
            "n_cal_good": int(cal_x.shape[0]),
            "n_test_good": int(test_good_x.shape[0]),
            "n_test_unseen_defects": int(cat_defects.shape[0]),
            "mean_test_good_score": round(float(np.mean(test_good_scores)), 4),
            "overall_unseen_image_auroc": round(overall_auroc, 4),
            "per_defect_class": per_class,
            "split_conformal_alpha_0_10": {
                "tau": round(cal_res.tau, 4),
                "n_cal": cal_res.n_cal,
                "beta_ci95": [
                    round(cal_res.beta_coverage_ci95_low, 4),
                    round(cal_res.beta_coverage_ci95_high, 4),
                ],
                "test_good_false_alarm_rate": round(good_far, 4),
                "overall_unseen_defect_recall": round(overall_recall, 4),
                "per_defect_recall": per_class_recall,
            },
        }
        runs.append(run_summary)
        print(
            f"KIRKLAND {backbone_name} top_m={top_m:2d}: unseen_auroc={overall_auroc:.4f} "
            f"tau={cal_res.tau:.3f} good_far={good_far:.3f} defect_recall={overall_recall:.3f}"
        )

        if top_m == 50:
            tag = "wrn50" if backbone_name == "wide_resnet50_2" else "r18"
            model.save(args.models_dir / f"kirkland_{tag}_r10_top50.npz")
            if backbone_name == "resnet18":
                guard.save_json(
                    args.conformal_out,
                    extra={
                        "backbone": backbone_name,
                        "coreset_ratio": ratio,
                        "score_top_m": top_m,
                        "dataset": "kirkland_good_only",
                    },
                )

    payload = {
        "dataset": "Kirkland bottles (good-only memory bank -> zero-shot unseen defects)",
        "crop_stats": crop_stats,
        "runs": runs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"Saved Kirkland zero-shot results to {args.out_json}")


if __name__ == "__main__":
    main()
