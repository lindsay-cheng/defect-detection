from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from defect_detection.conformal import (
    AnomalyConformalGuard,
    MondrianConformalGuard,
    evaluate_conformal_guard,
)
from defect_detection.datasets import (
    MVTEC_CATEGORIES,
    VISA_CATEGORIES,
    discover_mvtec_samples,
    discover_visa_samples,
    download_mvtec,
    download_visa,
    load_dataset_arrays,
    split_normal_calibration,
)
from defect_detection.export import (
    OnnxAnomalyRunner,
    TensorRTAnomalyRunner,
    benchmark_end_to_end_pipeline,
    benchmark_runner_latency,
    build_tensorrt_engine,
    export_dinomaly_onnx,
    verify_export_parity,
)
from defect_detection.metrics import evaluate_anomaly_predictions
from defect_detection.models import (
    DinomalyConfig,
    DinomalyModel,
    PatchCoreConfig,
    PatchCoreModel,
    train_dinomaly,
)


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


def _per_class_iters(
    n_train: int, batch_size: int = 16, max_epochs: int = 80, cap: int = 2000
) -> int:
    steps_per_epoch = max(1, math.ceil(n_train / max(1, min(batch_size, n_train))))
    return min(cap, max_epochs * steps_per_epoch)


def _eval_by_category(
    categories: list[str],
    labels: np.ndarray,
    scores: np.ndarray,
    masks: np.ndarray,
    amaps: np.ndarray,
    compute_pro: bool = True,
) -> dict[str, object]:
    per_cat: dict[str, dict[str, float]] = {}
    unique_cats = sorted(set(categories))
    cat_arr = np.asarray(categories)
    for cat in unique_cats:
        idx = cat_arr == cat
        per_cat[cat] = evaluate_anomaly_predictions(
            labels[idx],
            scores[idx],
            masks[idx],
            amaps[idx],
            compute_pro=compute_pro,
        )
    mean_metrics: dict[str, float] = {}
    keys = ["image_auroc", "pixel_auroc", "f1_max"] + (["aupro_030"] if compute_pro else [])
    for k in keys:
        vals = [
            per_cat[c][k] for c in unique_cats if k in per_cat[c] and math.isfinite(per_cat[c][k])
        ]
        mean_metrics[k] = round(float(np.mean(vals)), 4) if vals else float("nan")
    return {"mean": mean_metrics, "per_category": per_cat}


def run_smoke_preflight(data_root: Path, out_dir: Path, batch_size: int = 16) -> dict:
    out_json = out_dir / "results" / "stage0_smoke_preflight.json"
    if out_json.exists():
        return json.loads(out_json.read_text())

    smoke_cats = ["bottle", "screw"]
    download_mvtec(data_root / "mvtec", categories=smoke_cats)
    results: dict[str, object] = {}
    for cat in smoke_cats:
        tr = discover_mvtec_samples(data_root / "mvtec", [cat], "train")
        te = discover_mvtec_samples(data_root / "mvtec", [cat], "test")
        tr_x, _, _, _ = load_dataset_arrays(tr, 448, 392, True, False)
        te_x, te_m, te_y, _ = load_dataset_arrays(te, 448, 392, True, True)
        model = DinomalyModel(DinomalyConfig(backbone_name="dinov2_vits14_reg"), pretrained=True)
        iters = min(600, _per_class_iters(len(tr), batch_size))
        t0 = time.perf_counter()
        tr_stats = train_dinomaly(
            model, tr_x, total_iters=iters, batch_size=batch_size, log_every=200
        )
        scores, amaps = model.predict_tensors(te_x, batch_size=batch_size, compute_maps=True)
        metrics = evaluate_anomaly_predictions(te_y, scores, te_m, amaps, compute_pro=True)
        results[cat] = {"train_sec": round(time.perf_counter() - t0, 1), **tr_stats, **metrics}
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _save_json(out_json, results)
    return results


def run_mvtec_suite(data_root: Path, out_dir: Path, batch_size: int = 16) -> dict:
    mvtec_dir = data_root / "mvtec"
    download_mvtec(mvtec_dir, categories=MVTEC_CATEGORIES)
    ckpt_dir = out_dir / "checkpoints" / "mvtec"
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    summary_path = res_dir / "mvtec_15class_summary.json"
    summary: dict[str, object] = (
        json.loads(summary_path.read_text()) if summary_path.exists() else {}
    )

    for backbone_name, resize_s, img_s in [
        ("wide_resnet50_2", 224, 224),
        ("dinov2_vits14_reg", 392, 392),
    ]:
        key = f"patchcore_per_class_{backbone_name}"
        if key not in summary:
            per_cat = {}
            t0 = time.perf_counter()
            for idx, cat in enumerate(MVTEC_CATEGORIES, start=1):
                print(f"[mvtec {key}] ({idx}/{len(MVTEC_CATEGORIES)}) {cat}")
                tr = discover_mvtec_samples(mvtec_dir, [cat], "train")
                te = discover_mvtec_samples(mvtec_dir, [cat], "test")
                tr_x, _, _, _ = load_dataset_arrays(tr, resize_s, img_s, False, False)
                te_x, te_m, te_y, _ = load_dataset_arrays(te, resize_s, img_s, False, True)
                cfg = PatchCoreConfig(
                    backbone_name=backbone_name,
                    resize_size=resize_s,
                    image_size=img_s,
                    center_crop=False,
                    coreset_ratio=0.01,
                )
                pc = PatchCoreModel(cfg, pretrained=True)
                bank_n = pc.fit_from_tensors(tr_x, batch_size=batch_size)
                sc, am = pc.predict_tensors(te_x, batch_size=batch_size, compute_maps=True)
                m = evaluate_anomaly_predictions(te_y, sc, te_m, am, compute_pro=True)
                per_cat[cat] = {"bank_patches": bank_n, **m}
            mean_m = {
                k: round(float(np.mean([per_cat[c][k] for c in MVTEC_CATEGORIES])), 4)
                for k in ["image_auroc", "pixel_auroc", "aupro_030", "f1_max"]
            }
            summary[key] = {
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "mean": mean_m,
                "per_category": per_cat,
            }
            _save_json(summary_path, summary)

    if "patchcore_unified_dinov2_vits14_reg" not in summary:
        t0 = time.perf_counter()
        tr_by_cat = {}
        te_all_x, te_all_m, te_all_y, te_all_c = [], [], [], []
        for cat in MVTEC_CATEGORIES:
            tr = discover_mvtec_samples(mvtec_dir, [cat], "train")
            te = discover_mvtec_samples(mvtec_dir, [cat], "test")
            tr_x, _, _, _ = load_dataset_arrays(tr, 392, 392, False, False)
            te_x, te_m, te_y, te_c = load_dataset_arrays(te, 392, 392, False, True)
            tr_by_cat[cat] = tr_x
            te_all_x.append(te_x)
            te_all_m.append(te_m)
            te_all_y.append(te_y)
            te_all_c.extend(te_c)
        cfg = PatchCoreConfig(
            backbone_name="dinov2_vits14_reg",
            resize_size=392,
            image_size=392,
            center_crop=False,
            max_unified_bank=30000,
        )
        pc_u = PatchCoreModel(cfg, pretrained=True)
        bank_n = pc_u.fit_stratified_from_tensors(tr_by_cat, batch_size=batch_size)
        pc_u.save(ckpt_dir / "patchcore_unified_vits14.npz")
        sc, am = pc_u.predict_tensors(
            np.concatenate(te_all_x, axis=0), batch_size=batch_size, compute_maps=True
        )
        assert am is not None
        eval_res = _eval_by_category(
            te_all_c,
            np.concatenate(te_all_y, axis=0),
            sc,
            np.concatenate(te_all_m, axis=0),
            am,
            compute_pro=True,
        )
        summary["patchcore_unified_dinov2_vits14_reg"] = {
            "bank_patches": bank_n,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            **eval_res,
        }
        _save_json(summary_path, summary)
        del tr_by_cat, te_all_x, te_all_m, pc_u
        gc.collect()

    if "dinomaly_per_class_vits14" not in summary:
        per_cat = {}
        t0 = time.perf_counter()
        for idx, cat in enumerate(MVTEC_CATEGORIES, start=1):
            cat_json = res_dir / f"mvtec_dinomaly_pc_{cat}.json"
            if cat_json.exists():
                per_cat[cat] = json.loads(cat_json.read_text())
                continue
            print(f"[mvtec dinomaly per-class] ({idx}/{len(MVTEC_CATEGORIES)}) {cat}")
            tr = discover_mvtec_samples(mvtec_dir, [cat], "train")
            te = discover_mvtec_samples(mvtec_dir, [cat], "test")
            tr_x, _, _, _ = load_dataset_arrays(tr, 392, 392, False, False)
            te_x, te_m, te_y, _ = load_dataset_arrays(te, 392, 392, False, True)
            iters = _per_class_iters(len(tr), batch_size=batch_size, max_epochs=80, cap=2000)
            model = DinomalyModel(
                DinomalyConfig(
                    backbone_name="dinov2_vits14_reg",
                    resize_size=392,
                    image_size=392,
                    center_crop=False,
                ),
                pretrained=True,
            )
            tr_info = train_dinomaly(
                model,
                tr_x,
                total_iters=iters,
                batch_size=batch_size,
                checkpoint_path=ckpt_dir / f"dinomaly_pc_{cat}.pt",
                save_every=1000,
                log_every=500,
            )
            sc, am = model.predict_tensors(te_x, batch_size=batch_size, compute_maps=True)
            m = evaluate_anomaly_predictions(te_y, sc, te_m, am, compute_pro=True)
            row = {"iters": iters, **tr_info, **m}
            _save_json(cat_json, row)
            per_cat[cat] = row
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        mean_m = {
            k: round(float(np.mean([per_cat[c][k] for c in MVTEC_CATEGORIES])), 4)
            for k in ["image_auroc", "pixel_auroc", "aupro_030", "f1_max"]
        }
        summary["dinomaly_per_class_vits14"] = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "mean": mean_m,
            "per_category": per_cat,
        }
        _save_json(summary_path, summary)

    if "dinomaly_unified_vits14" not in summary:
        t0 = time.perf_counter()
        tr_all = discover_mvtec_samples(mvtec_dir, MVTEC_CATEGORIES, "train")
        te_all = discover_mvtec_samples(mvtec_dir, MVTEC_CATEGORIES, "test")
        tr_x, _, _, _ = load_dataset_arrays(tr_all, 392, 392, False, False)
        te_x, te_m, te_y, te_c = load_dataset_arrays(te_all, 392, 392, False, True)
        model = DinomalyModel(
            DinomalyConfig(
                backbone_name="dinov2_vits14_reg",
                resize_size=392,
                image_size=392,
                center_crop=False,
            ),
            pretrained=True,
        )
        ckpt_path = ckpt_dir / "dinomaly_unified_vits14.pt"
        tr_info = train_dinomaly(
            model,
            tr_x,
            total_iters=10000,
            batch_size=batch_size,
            checkpoint_path=ckpt_path,
            save_every=2000,
            log_every=500,
        )
        sc, am = model.predict_tensors(te_x, batch_size=batch_size, compute_maps=True)
        assert am is not None
        eval_res = _eval_by_category(te_c, te_y, sc, te_m, am, compute_pro=True)
        summary["dinomaly_unified_vits14"] = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            **tr_info,
            **eval_res,
        }
        _save_json(summary_path, summary)
        del model, tr_x, te_x, te_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "conformal_protocol_b_mvtec" not in summary:
        tr_all = discover_mvtec_samples(mvtec_dir, MVTEC_CATEGORIES, "train")
        te_all = discover_mvtec_samples(mvtec_dir, MVTEC_CATEGORIES, "test")
        fit_s, cal_s = split_normal_calibration(tr_all, cal_fraction=0.5, seed=42)
        fit_x, _, _, _ = load_dataset_arrays(fit_s, 392, 392, False, False)
        cal_x, _, _, cal_c = load_dataset_arrays(cal_s, 392, 392, False, False)
        te_x, _, te_y, te_c = load_dataset_arrays(te_all, 392, 392, False, True)
        model_b = DinomalyModel(
            DinomalyConfig(
                backbone_name="dinov2_vits14_reg",
                resize_size=392,
                image_size=392,
                center_crop=False,
            ),
            pretrained=True,
        )
        train_dinomaly(
            model_b,
            fit_x,
            total_iters=6000,
            batch_size=batch_size,
            checkpoint_path=ckpt_dir / "dinomaly_unified_protocol_b.pt",
            save_every=2000,
            log_every=1000,
        )
        cal_sc, _ = model_b.predict_tensors(cal_x, batch_size=batch_size, compute_maps=False)
        te_sc, _ = model_b.predict_tensors(te_x, batch_size=batch_size, compute_maps=False)
        cal_by_cat: dict[str, list[float]] = {}
        for s, c in zip(cal_sc.tolist(), cal_c, strict=True):
            cal_by_cat.setdefault(c, []).append(float(s))
        conf_report: dict[str, object] = {
            "n_fit": len(fit_s),
            "n_cal": len(cal_s),
            "n_cal_per_category": {c: len(v) for c, v in sorted(cal_by_cat.items())},
            "alphas": {},
        }
        for alpha in [0.05, 0.10]:
            m_guard, _, p_res = MondrianConformalGuard.fit(
                {c: np.asarray(v, dtype=np.float64) for c, v in cal_by_cat.items()},
                alpha=alpha,
            )
            p_guard = AnomalyConformalGuard.from_calibration(p_res)
            conf_report["alphas"][f"{alpha:.2f}"] = {
                "mondrian": evaluate_conformal_guard(m_guard, te_y, te_sc, categories=te_c),
                "pooled": evaluate_conformal_guard(p_guard, te_y, te_sc),
            }
        summary["conformal_protocol_b_mvtec"] = conf_report
        _save_json(summary_path, summary)
        del model_b, fit_x, cal_x, te_x
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summary


def run_visa_suite(data_root: Path, out_dir: Path, batch_size: int = 16) -> dict:
    visa_dir = data_root / "visa"
    download_visa(visa_dir)
    ckpt_dir = out_dir / "checkpoints" / "visa"
    res_dir = out_dir / "results"
    summary_path = res_dir / "visa_12class_summary.json"
    summary: dict[str, object] = (
        json.loads(summary_path.read_text()) if summary_path.exists() else {}
    )

    if "patchcore_per_class_dinov2_vits14_reg" not in summary:
        per_cat = {}
        t0 = time.perf_counter()
        for cat in VISA_CATEGORIES:
            tr = discover_visa_samples(visa_dir, [cat], "train")
            te = discover_visa_samples(visa_dir, [cat], "test")
            tr_x, _, _, _ = load_dataset_arrays(tr, 392, 392, False, False)
            te_x, te_m, te_y, _ = load_dataset_arrays(te, 392, 392, False, True)
            cfg = PatchCoreConfig(
                backbone_name="dinov2_vits14_reg",
                resize_size=392,
                image_size=392,
                center_crop=False,
                coreset_ratio=0.01,
            )
            pc = PatchCoreModel(cfg, pretrained=True)
            bank_n = pc.fit_from_tensors(tr_x, batch_size=batch_size)
            sc, am = pc.predict_tensors(te_x, batch_size=batch_size, compute_maps=True)
            m = evaluate_anomaly_predictions(te_y, sc, te_m, am, compute_pro=True)
            per_cat[cat] = {"bank_patches": bank_n, **m}
        mean_m = {
            k: round(float(np.mean([per_cat[c][k] for c in VISA_CATEGORIES])), 4)
            for k in ["image_auroc", "pixel_auroc", "aupro_030", "f1_max"]
        }
        summary["patchcore_per_class_dinov2_vits14_reg"] = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "mean": mean_m,
            "per_category": per_cat,
        }
        _save_json(summary_path, summary)

    if "patchcore_unified_dinov2_vits14_reg" not in summary:
        t0 = time.perf_counter()
        tr_by_cat = {}
        te_all_x, te_all_m, te_all_y, te_all_c = [], [], [], []
        for cat in VISA_CATEGORIES:
            tr = discover_visa_samples(visa_dir, [cat], "train")
            te = discover_visa_samples(visa_dir, [cat], "test")
            tr_x, _, _, _ = load_dataset_arrays(tr, 392, 392, False, False)
            te_x, te_m, te_y, te_c = load_dataset_arrays(te, 392, 392, False, True)
            tr_by_cat[cat] = tr_x
            te_all_x.append(te_x)
            te_all_m.append(te_m)
            te_all_y.append(te_y)
            te_all_c.extend(te_c)
        cfg = PatchCoreConfig(
            backbone_name="dinov2_vits14_reg",
            resize_size=392,
            image_size=392,
            center_crop=False,
            max_unified_bank=36000,
        )
        pc_u = PatchCoreModel(cfg, pretrained=True)
        bank_n = pc_u.fit_stratified_from_tensors(tr_by_cat, batch_size=batch_size)
        pc_u.save(ckpt_dir / "visa_patchcore_unified_vits14.npz")
        sc, am = pc_u.predict_tensors(
            np.concatenate(te_all_x, axis=0), batch_size=batch_size, compute_maps=True
        )
        assert am is not None
        eval_res = _eval_by_category(
            te_all_c,
            np.concatenate(te_all_y, axis=0),
            sc,
            np.concatenate(te_all_m, axis=0),
            am,
            compute_pro=True,
        )
        summary["patchcore_unified_dinov2_vits14_reg"] = {
            "bank_patches": bank_n,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            **eval_res,
        }
        _save_json(summary_path, summary)
        del tr_by_cat, te_all_x, te_all_m, pc_u
        gc.collect()

    if "dinomaly_unified_vits14" not in summary:
        t0 = time.perf_counter()
        tr_all = discover_visa_samples(visa_dir, VISA_CATEGORIES, "train")
        te_all = discover_visa_samples(visa_dir, VISA_CATEGORIES, "test")
        tr_x, _, _, _ = load_dataset_arrays(tr_all, 392, 392, False, False)
        te_x, te_m, te_y, te_c = load_dataset_arrays(te_all, 392, 392, False, True)
        cfg = DinomalyConfig(
            backbone_name="dinov2_vits14_reg",
            resize_size=392,
            image_size=392,
            center_crop=False,
        )
        model = DinomalyModel(cfg, pretrained=True)
        tr_info = train_dinomaly(
            model,
            tr_x,
            total_iters=10000,
            batch_size=batch_size,
            checkpoint_path=ckpt_dir / "visa_dinomaly_unified_vits14.pt",
            save_every=2000,
            log_every=500,
        )
        sc, am = model.predict_tensors(te_x, batch_size=batch_size, compute_maps=True)
        assert am is not None
        eval_res = _eval_by_category(te_c, te_y, sc, te_m, am, compute_pro=True)
        summary["dinomaly_unified_vits14"] = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            **tr_info,
            **eval_res,
        }
        _save_json(summary_path, summary)
        del model, tr_x, te_x, te_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "dinomaly_per_class_ablations" not in summary:
        ablations = {}
        for cat in ["pcb1", "macaroni2"]:
            tr = discover_visa_samples(visa_dir, [cat], "train")
            te = discover_visa_samples(visa_dir, [cat], "test")
            tr_x, _, _, _ = load_dataset_arrays(tr, 392, 392, False, False)
            te_x, te_m, te_y, _ = load_dataset_arrays(te, 392, 392, False, True)
            iters = _per_class_iters(len(tr), batch_size=batch_size, max_epochs=80, cap=2000)
            cfg = DinomalyConfig(
                backbone_name="dinov2_vits14_reg",
                resize_size=392,
                image_size=392,
                center_crop=False,
            )
            model = DinomalyModel(cfg, pretrained=True)
            tr_info = train_dinomaly(
                model,
                tr_x,
                total_iters=iters,
                batch_size=batch_size,
                checkpoint_path=ckpt_dir / f"visa_dinomaly_pc_{cat}.pt",
                save_every=1000,
                log_every=500,
            )
            sc, am = model.predict_tensors(te_x, batch_size=batch_size, compute_maps=True)
            m = evaluate_anomaly_predictions(te_y, sc, te_m, am, compute_pro=True)
            ablations[cat] = {"iters": iters, **tr_info, **m}
            del model
            gc.collect()
        summary["dinomaly_per_class_ablations"] = ablations
        _save_json(summary_path, summary)

    if "conformal_protocol_b_visa" not in summary:
        tr_all = discover_visa_samples(visa_dir, VISA_CATEGORIES, "train")
        te_all = discover_visa_samples(visa_dir, VISA_CATEGORIES, "test")
        fit_s, cal_s = split_normal_calibration(tr_all, cal_count=200, seed=42)
        fit_x, _, _, _ = load_dataset_arrays(fit_s, 392, 392, False, False)
        cal_x, _, _, cal_c = load_dataset_arrays(cal_s, 392, 392, False, False)
        te_x, _, te_y, te_c = load_dataset_arrays(te_all, 392, 392, False, True)
        cfg = DinomalyConfig(
            backbone_name="dinov2_vits14_reg",
            resize_size=392,
            image_size=392,
            center_crop=False,
        )
        model_b = DinomalyModel(cfg, pretrained=True)
        train_dinomaly(
            model_b,
            fit_x,
            total_iters=8000,
            batch_size=batch_size,
            checkpoint_path=ckpt_dir / "visa_dinomaly_protocol_b.pt",
            save_every=2000,
            log_every=1000,
        )
        cal_sc, _ = model_b.predict_tensors(cal_x, batch_size=batch_size, compute_maps=False)
        te_sc, _ = model_b.predict_tensors(te_x, batch_size=batch_size, compute_maps=False)
        cal_by_cat: dict[str, list[float]] = {}
        for s, c in zip(cal_sc.tolist(), cal_c, strict=True):
            cal_by_cat.setdefault(c, []).append(float(s))
        conf_report: dict[str, object] = {
            "n_fit": len(fit_s),
            "n_cal": len(cal_s),
            "n_cal_per_category": {c: len(v) for c, v in sorted(cal_by_cat.items())},
            "alphas": {},
        }
        for alpha in [0.01, 0.05, 0.10]:
            m_guard, _, p_res = MondrianConformalGuard.fit(
                {c: np.asarray(v, dtype=np.float64) for c, v in cal_by_cat.items()},
                alpha=alpha,
            )
            p_guard = AnomalyConformalGuard.from_calibration(p_res)
            conf_report["alphas"][f"{alpha:.2f}"] = {
                "mondrian": evaluate_conformal_guard(m_guard, te_y, te_sc, categories=te_c),
                "pooled": evaluate_conformal_guard(p_guard, te_y, te_sc),
            }
        summary["conformal_protocol_b_visa"] = conf_report
        _save_json(summary_path, summary)
        del model_b, fit_x, cal_x, te_x
        gc.collect()

    return summary


def run_tensorrt_benchmark(out_dir: Path) -> dict:
    ckpt_path = out_dir / "checkpoints" / "mvtec" / "dinomaly_unified_vits14.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing trained Dinomaly checkpoint: {ckpt_path}")
    out_json = out_dir / "results" / "cuda_tensorrt_benchmark.json"
    model = DinomalyModel.load(ckpt_path, pretrained=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(model.device_obj)
    report: dict[str, object] = {"gpu": gpu_name, "batches": {}}

    compiled = torch.compile(model) if torch.cuda.is_available() else None
    rng = np.random.default_rng(7)

    for bs in [1, 8]:
        sample = rng.standard_normal((bs, 3, 392, 392)).astype(np.float32)
        sample_t = torch.from_numpy(sample).to(model.device_obj)

        def _eager_fp32(_x, t=sample_t):
            with torch.no_grad():
                return model.forward_anomaly_grid(t)

        def _eager_bf16(_x, t=sample_t):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return model.forward_anomaly_grid(t)

        row: dict[str, object] = {
            "pytorch_eager_fp32": benchmark_runner_latency(_eager_fp32, sample, _sync_cuda, 10, 50),
        }
        if torch.cuda.is_available():
            row["pytorch_eager_bf16"] = benchmark_runner_latency(
                _eager_bf16, sample, _sync_cuda, 10, 50
            )
            if compiled is not None:

                def _compiled_bf16(_x, t=sample_t):
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        return compiled(t)

                row["pytorch_compile_bf16"] = benchmark_runner_latency(
                    _compiled_bf16, sample, _sync_cuda, 10, 50
                )

        onnx_path = out_dir / "exports" / f"dinomaly_vits14_b{bs}.onnx"
        export_dinomaly_onnx(model, onnx_path, batch_size=bs, opset_version=17)
        ort_runner = OnnxAnomalyRunner(onnx_path)
        row["onnx_mb"] = round(onnx_path.stat().st_size / (1024 * 1024), 2)
        row["onnx_parity"] = verify_export_parity(model, ort_runner, sample, max_abs_tol=1e-2)

        if torch.cuda.is_available():
            onnx_fp16_path = out_dir / "exports" / f"dinomaly_vits14_b{bs}_mixed_fp16.onnx"
            export_dinomaly_onnx(
                model, onnx_fp16_path, batch_size=bs, opset_version=17, mixed_fp16=True
            )
            eng_path = out_dir / "exports" / f"dinomaly_vits14_b{bs}_fp16.engine"
            _, trt_layers = build_tensorrt_engine(onnx_fp16_path, eng_path, precision="fp16")
            trt_runner = TensorRTAnomalyRunner(eng_path)
            row["trt_fp16_mb"] = round(eng_path.stat().st_size / (1024 * 1024), 2)
            row["trt_fp16_layers"] = trt_layers
            row["trt_fp16_parity"] = verify_export_parity(
                model, trt_runner, sample, max_abs_tol=1e-2
            )

            def _trt_cuda(_x, t=sample_t, r=trt_runner):
                return r.run_cuda_tensor(t)

            row["trt_fp16_latency"] = benchmark_runner_latency(
                _trt_cuda, sample, _sync_cuda, 15, 100
            )

            onnx_bf16_path = out_dir / "exports" / f"dinomaly_vits14_b{bs}_mixed_bf16.onnx"
            export_dinomaly_onnx(
                model, onnx_bf16_path, batch_size=bs, opset_version=17, mixed_bf16=True
            )
            eng_bf16_path = out_dir / "exports" / f"dinomaly_vits14_b{bs}_bf16.engine"
            _, trt_bf16_layers = build_tensorrt_engine(
                onnx_bf16_path, eng_bf16_path, precision="bf16"
            )
            trt_bf16_runner = TensorRTAnomalyRunner(eng_bf16_path)
            row["trt_bf16_mb"] = round(eng_bf16_path.stat().st_size / (1024 * 1024), 2)
            row["trt_bf16_layers"] = trt_bf16_layers
            row["trt_bf16_parity"] = verify_export_parity(
                model, trt_bf16_runner, sample, max_abs_tol=1e-2
            )

            def _trt_bf16_cuda(_x, t=sample_t, r=trt_bf16_runner):
                return r.run_cuda_tensor(t)

            row["trt_bf16_latency"] = benchmark_runner_latency(
                _trt_bf16_cuda, sample, _sync_cuda, 15, 100
            )
            if bs == 1:
                import cv2

                synthetic_bgr = np.full((392, 392, 3), 128, dtype=np.uint8)
                ok, enc = cv2.imencode(".png", synthetic_bgr)
                if ok:
                    row["trt_bf16_end_to_end"] = benchmark_end_to_end_pipeline(
                        trt_bf16_runner,
                        enc.tobytes(),
                        image_size=392,
                        gaussian_sigma=model.config.gaussian_sigma,
                        warmup=10,
                        iters=50,
                    )

        report["batches"][str(bs)] = row

    _save_json(out_json, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/content/data"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--stage",
        choices=["all", "smoke", "mvtec", "visa", "tensorrt"],
        default="all",
    )
    args = parser.parse_args()

    if args.stage in ("all", "smoke"):
        print("Running Stage 0: 2-class smoke preflight...")
        smoke = run_smoke_preflight(args.data_root, args.out_dir, batch_size=args.batch_size)
        print(json.dumps(smoke, indent=2))
    if args.stage in ("all", "mvtec"):
        print("Running Stage 1: MVTec AD 15-class 2x2 + Protocol B Conformal...")
        run_mvtec_suite(args.data_root, args.out_dir, batch_size=args.batch_size)
    if args.stage in ("all", "visa"):
        print("Running Stage 2: VisA 12-class + Protocol B Conformal...")
        run_visa_suite(args.data_root, args.out_dir, batch_size=args.batch_size)
    if args.stage in ("all", "tensorrt"):
        print("Running Stage 3: CUDA PyTorch vs TensorRT Benchmark...")
        trt = run_tensorrt_benchmark(args.out_dir)
        print(json.dumps(trt, indent=2))


if __name__ == "__main__":
    main()
