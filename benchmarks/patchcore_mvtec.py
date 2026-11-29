from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, roc_auc_score

from defect_detection.anomaly import (
    AnomalyConformalGuard,
    CoreMLFeatureExtractor,
    PatchCoreConfig,
    PatchCoreModel,
    calibrate_split_conformal,
    export_backbone_coreml,
    preprocess_bgr_image,
)


def _load_mvtec_bottle(
    root: Path,
    resize_size: int = 256,
    image_size: int = 224,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    train_paths = sorted((root / "train" / "good").glob("*.png"))
    train_tensors = []
    for p in train_paths:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to read {p}")
        train_tensors.append(
            preprocess_bgr_image(
                img, resize_size=resize_size, image_size=image_size, center_crop=True
            )
        )

    test_tensors = []
    test_labels = []
    test_masks = []
    test_types = []
    for defect_dir in sorted((root / "test").iterdir()):
        if not defect_dir.is_dir():
            continue
        defect_name = defect_dir.name
        is_defect = 0 if defect_name == "good" else 1
        for p in sorted(defect_dir.glob("*.png")):
            img = cv2.imread(str(p))
            if img is None:
                raise RuntimeError(f"Failed to read {p}")
            test_tensors.append(
                preprocess_bgr_image(
                    img, resize_size=resize_size, image_size=image_size, center_crop=True
                )
            )
            test_labels.append(is_defect)
            test_types.append(defect_name)
            if is_defect == 0:
                test_masks.append(np.zeros((image_size, image_size), dtype=np.uint8))
            else:
                mask_path = root / "ground_truth" / defect_name / f"{p.stem}_mask.png"
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise RuntimeError(f"Failed to read {mask_path}")
                resized_m = cv2.resize(
                    mask, (resize_size, resize_size), interpolation=cv2.INTER_NEAREST
                )
                offset = (resize_size - image_size) // 2
                cropped_m = resized_m[offset : offset + image_size, offset : offset + image_size]
                test_masks.append((cropped_m > 0).astype(np.uint8))

    return (
        np.stack(train_tensors, axis=0),
        np.stack(test_tensors, axis=0),
        np.array(test_labels, dtype=np.int32),
        np.stack(test_masks, axis=0),
        test_types,
    )


def _compute_f1_max(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    denom = precision[:-1] + recall[:-1]
    f1 = np.zeros_like(denom, dtype=np.float64)
    np.divide(2.0 * precision[:-1] * recall[:-1], denom, out=f1, where=denom > 0)
    best_idx = int(np.argmax(f1))
    return float(f1[best_idx]), float(thresholds[best_idx])


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _benchmark_single_image_latency(
    model: PatchCoreModel,
    sample_nchw: np.ndarray,
    warmup: int = 10,
    iters: int = 40,
    external_extractor=None,
) -> dict[str, float]:
    for _ in range(warmup):
        model.predict_tensors(
            sample_nchw, batch_size=1, compute_maps=True, external_extractor=external_extractor
        )
        _sync_device(model.device)

    timings_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.predict_tensors(
            sample_nchw, batch_size=1, compute_maps=True, external_extractor=external_extractor
        )
        _sync_device(model.device)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(timings_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    return {
        "p50_ms": round(p50, 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "fps_p50": round(1000.0 / max(p50, 1e-6), 1),
    }


def _evaluate_split_conformal(
    train_x: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    backbone_name: str,
    coreset_ratio: float,
    n_cal: int = 50,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(train_x.shape[0])
    cal_idx = perm[:n_cal]
    fit_idx = perm[n_cal:]

    cfg = PatchCoreConfig(backbone_name=backbone_name, coreset_ratio=coreset_ratio, seed=seed)
    model = PatchCoreModel(config=cfg, pretrained=True)
    bank_size = model.fit_from_tensors(train_x[fit_idx], batch_size=16)

    cal_scores, _ = model.predict_tensors(train_x[cal_idx], batch_size=16, compute_maps=False)
    test_scores, _ = model.predict_tensors(test_x, batch_size=16, compute_maps=False)

    results = {
        "backbone": backbone_name,
        "coreset_ratio": coreset_ratio,
        "n_fit": int(fit_idx.size),
        "n_cal": int(cal_idx.size),
        "bank_patches": bank_size,
        "test_image_auroc": round(float(roc_auc_score(test_y, test_scores)), 4),
        "alphas": {},
    }
    normal_mask = test_y == 0
    defect_mask = test_y == 1
    for alpha in (0.05, 0.10):
        cal_res = calibrate_split_conformal(cal_scores, alpha=alpha)
        guard = AnomalyConformalGuard.from_calibration(cal_res)
        test_preds = np.array([guard.is_anomalous(float(s)) for s in test_scores], dtype=bool)
        far = float(np.mean(test_preds[normal_mask]))
        recall = float(np.mean(test_preds[defect_mask]))
        results["alphas"][f"{alpha:.2f}"] = {
            "tau": round(cal_res.tau, 4),
            "nominal_coverage": cal_res.nominal_coverage,
            "beta_ci95": [
                round(cal_res.beta_coverage_ci95_low, 4),
                round(cal_res.beta_coverage_ci95_high, 4),
            ],
            "test_normal_false_alarm_rate": round(far, 4),
            "test_defect_recall": round(recall, 4),
            "test_normal_count": int(normal_mask.sum()),
            "test_defect_count": int(defect_mask.sum()),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mvtec-dir", type=Path, default=Path("dataset/mvtec/bottle"))
    parser.add_argument(
        "--out-json", type=Path, default=Path("benchmarks/results/patchcore_mvtec_bottle.json")
    )
    parser.add_argument(
        "--models-dir", type=Path, default=Path("benchmarks/patchcore_models")
    )
    args = parser.parse_args()

    train_x, test_x, test_y, test_masks, test_types = _load_mvtec_bottle(args.mvtec_dir)
    sample = test_x[:1]

    pareto_rows = []
    sweep_plan = [
        ("wide_resnet50_2", [0.25, 0.10, 0.05, 0.01]),
        ("resnet18", [1.00, 0.10, 0.05, 0.01]),
    ]

    best_wrn_10 = None
    best_r18_10 = None
    best_wrn_01 = None
    best_r18_01 = None

    for backbone_name, ratios in sweep_plan:
        base_cfg = PatchCoreConfig(backbone_name=backbone_name, coreset_ratio=1.0)
        extractor_model = PatchCoreModel(config=base_cfg, pretrained=True)
        train_feats = extractor_model.extract_feature_maps(train_x, batch_size=16)
        test_feats = extractor_model.extract_feature_maps(test_x, batch_size=16)

        n_tr, c_dim, hp, wp = train_feats.shape
        all_patches = np.transpose(train_feats, (0, 2, 3, 1)).reshape(n_tr * hp * wp, c_dim)

        for ratio in ratios:
            cfg = PatchCoreConfig(backbone_name=backbone_name, coreset_ratio=ratio)
            model = PatchCoreModel(config=cfg, pretrained=False)
            model.extractor = extractor_model.extractor

            t0 = time.perf_counter()
            from defect_detection.anomaly.patchcore import greedy_coreset_indices

            idx = greedy_coreset_indices(
                all_patches,
                ratio=ratio,
                projection_dim=cfg.projection_dim,
                seed=cfg.seed,
                device=model.device,
            )
            fit_sec = time.perf_counter() - t0
            model.set_memory_bank(all_patches[idx], (hp, wp))

            scores, amaps = model.score_feature_maps(test_feats, compute_maps=True)
            assert amaps is not None
            img_auroc = float(roc_auc_score(test_y, scores))
            pix_auroc = float(roc_auc_score(test_masks.reshape(-1), amaps.reshape(-1)))
            f1_max, f1_thresh = _compute_f1_max(test_y, scores)

            lat_mps = _benchmark_single_image_latency(model, sample, warmup=8, iters=30)
            bank_mb = (int(idx.size) * c_dim * 4) / (1024.0 * 1024.0)

            row = {
                "backbone": backbone_name,
                "coreset_ratio": ratio,
                "bank_patches": int(idx.size),
                "feature_dim": int(c_dim),
                "bank_mb": round(bank_mb, 2),
                "coreset_fit_sec": round(fit_sec, 2),
                "image_auroc": round(img_auroc, 4),
                "pixel_auroc": round(pix_auroc, 4),
                "f1_max": round(f1_max, 4),
                "f1_threshold": round(f1_thresh, 4),
                "latency_mps": lat_mps,
            }
            pareto_rows.append(row)
            print(
                f"{backbone_name:16s} ratio={ratio:4.2f} patches={idx.size:6d} "
                f"img_auroc={img_auroc:.4f} pix_auroc={pix_auroc:.4f} "
                f"f1={f1_max:.4f} mps_p50={lat_mps['p50_ms']:.2f}ms"
            )

            if backbone_name == "wide_resnet50_2" and abs(ratio - 0.10) < 1e-6:
                best_wrn_10 = model
                model.save(args.models_dir / "mvtec_bottle_wrn50_r10.npz")
            if backbone_name == "wide_resnet50_2" and abs(ratio - 0.01) < 1e-6:
                best_wrn_01 = model
                model.save(args.models_dir / "mvtec_bottle_wrn50_r01.npz")
            if backbone_name == "resnet18" and abs(ratio - 0.10) < 1e-6:
                best_r18_10 = model
                model.save(args.models_dir / "mvtec_bottle_r18_r10.npz")
            if backbone_name == "resnet18" and abs(ratio - 0.01) < 1e-6:
                best_r18_01 = model
                model.save(args.models_dir / "mvtec_bottle_r18_r01.npz")

    coreml_extractors: dict[str, CoreMLFeatureExtractor] = {}
    runtime_benchmarks = []
    for label, mdl in [
        ("wide_resnet50_2_r10", best_wrn_10),
        ("wide_resnet50_2_r01", best_wrn_01),
        ("resnet18_r10", best_r18_10),
        ("resnet18_r01", best_r18_01),
    ]:
        if mdl is None:
            continue
        cpu_mdl = PatchCoreModel(config=mdl.config, pretrained=True, device="cpu")
        assert mdl.memory_bank is not None and mdl.patch_grid_shape is not None
        cpu_mdl.set_memory_bank(mdl.memory_bank, mdl.patch_grid_shape)
        lat_cpu = _benchmark_single_image_latency(cpu_mdl, sample, warmup=5, iters=20)
        lat_mps = _benchmark_single_image_latency(mdl, sample, warmup=10, iters=40)

        bname = mdl.config.backbone_name
        if bname not in coreml_extractors:
            mlpkg_path = args.models_dir / f"{bname}_fp16.mlpackage"
            export_backbone_coreml(
                cpu_mdl.extractor, mlpkg_path, image_size=mdl.config.image_size, fp16=True
            )
            coreml_extractors[bname] = CoreMLFeatureExtractor(mlpkg_path)
        coreml_ext = coreml_extractors[bname]

        lat_coreml_cpu_knn = _benchmark_single_image_latency(
            cpu_mdl, sample, warmup=10, iters=40, external_extractor=coreml_ext
        )
        lat_coreml_mps_knn = _benchmark_single_image_latency(
            mdl, sample, warmup=10, iters=40, external_extractor=coreml_ext
        )
        coreml_scores, _ = cpu_mdl.predict_tensors(
            test_x, batch_size=16, compute_maps=False, external_extractor=coreml_ext
        )
        coreml_auroc = float(roc_auc_score(test_y, coreml_scores))

        entry = {
            "config": label,
            "cpu": lat_cpu,
            "mps": lat_mps,
            "coreml_fp16_cpu_knn": lat_coreml_cpu_knn,
            "coreml_fp16_mps_knn": lat_coreml_mps_knn,
            "coreml_fp16_image_auroc": round(coreml_auroc, 4),
            "speedup_coreml_cpu_knn_vs_cpu": round(
                lat_cpu["p50_ms"] / max(lat_coreml_cpu_knn["p50_ms"], 1e-6), 2
            ),
        }
        runtime_benchmarks.append(entry)
        print(
            f"RUNTIME {label}: cpu={lat_cpu['p50_ms']}ms mps={lat_mps['p50_ms']}ms "
            f"coreml+cpu_knn={lat_coreml_cpu_knn['p50_ms']}ms "
            f"coreml+mps_knn={lat_coreml_mps_knn['p50_ms']}ms auroc={coreml_auroc:.4f}"
        )

    conformal_wrn = _evaluate_split_conformal(
        train_x, test_x, test_y, backbone_name="wide_resnet50_2", coreset_ratio=0.10, n_cal=50
    )
    conformal_r18 = _evaluate_split_conformal(
        train_x, test_x, test_y, backbone_name="resnet18", coreset_ratio=0.10, n_cal=50
    )

    payload = {
        "dataset": {
            "name": "MVTec AD bottle",
            "train_normal": int(train_x.shape[0]),
            "test_total": int(test_x.shape[0]),
            "test_normal": int((test_y == 0).sum()),
            "test_defect": int((test_y == 1).sum()),
            "defect_types": sorted(set(test_types) - {"good"}),
        },
        "pareto_sweep": pareto_rows,
        "runtime_benchmarks": runtime_benchmarks,
        "split_conformal": [conformal_wrn, conformal_r18],
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"Saved MVTec AD benchmark to {args.out_json}")


if __name__ == "__main__":
    main()
