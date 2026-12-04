from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from defect_detection.conformal import calibrate_per_class, evaluate_thresholds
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
from defect_detection.dinomaly import DinomalyConfig, DinomalyModel, train_dinomaly
from defect_detection.export import (
    OnnxAnomalyRunner,
    TensorRTAnomalyRunner,
    benchmark_runner_latency,
    build_tensorrt_engine,
    export_dinomaly_onnx,
    verify_export_parity,
)
from defect_detection.metrics import evaluate_anomaly_predictions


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


def _eval_by_category(
    categories: list[str],
    labels: np.ndarray,
    scores: np.ndarray,
    masks: np.ndarray,
    amaps: np.ndarray,
) -> dict[str, object]:
    per_cat: dict[str, dict[str, float]] = {}
    unique_cats = sorted(set(categories))
    cat_arr = np.asarray(categories)
    for cat in unique_cats:
        idx = cat_arr == cat
        per_cat[cat] = evaluate_anomaly_predictions(
            labels[idx], scores[idx], masks[idx], amaps[idx]
        )
    mean_metrics: dict[str, float] = {}
    for k in ("image_auroc", "pixel_auroc"):
        vals = [
            per_cat[c][k]
            for c in unique_cats
            if k in per_cat[c] and math.isfinite(per_cat[c][k])
        ]
        mean_metrics[k] = round(float(np.mean(vals)), 4) if vals else float("nan")
    return {"mean": mean_metrics, "per_category": per_cat}


def _run_conformal_eval(
    fit_samples,
    cal_samples,
    test_samples,
    ckpt_path: Path,
    total_iters: int,
    batch_size: int,
    alphas: list[float],
) -> dict[str, object]:
    fit_x, _, _, _ = load_dataset_arrays(fit_samples, 392, 392, False, False)
    cal_x, _, _, cal_c = load_dataset_arrays(cal_samples, 392, 392, False, False)
    te_x, _, te_y, te_c = load_dataset_arrays(test_samples, 392, 392, False, True)
    model = DinomalyModel(DinomalyConfig(), pretrained=True)
    train_dinomaly(
        model,
        fit_x,
        total_iters=total_iters,
        batch_size=batch_size,
        checkpoint_path=ckpt_path,
        save_every=2000,
        log_every=1000,
    )
    cal_sc, _ = model.predict_tensors(cal_x, batch_size=batch_size, compute_maps=False)
    te_sc, _ = model.predict_tensors(te_x, batch_size=batch_size, compute_maps=False)
    cal_by_cat: dict[str, list[float]] = {}
    for s, c in zip(cal_sc.tolist(), cal_c, strict=True):
        cal_by_cat.setdefault(c, []).append(float(s))
    arr_by_cat = {c: np.asarray(v, dtype=np.float64) for c, v in cal_by_cat.items()}
    report: dict[str, object] = {"n_fit": len(fit_samples), "n_cal": len(cal_samples), "alphas": {}}
    for alpha in alphas:
        per_cat, pooled = calibrate_per_class(arr_by_cat, alpha=alpha)
        report["alphas"][f"{alpha:.2f}"] = {
            "per_class": evaluate_thresholds(
                te_y, te_sc, per_cat, categories=te_c, fallback_tau=pooled
            ),
            "pooled": evaluate_thresholds(te_y, te_sc, pooled),
        }
    del model, fit_x, cal_x, te_x
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def run_mvtec_suite(data_root: Path, out_dir: Path, batch_size: int = 16) -> dict:
    mvtec_dir = data_root / "mvtec"
    download_mvtec(mvtec_dir, categories=MVTEC_CATEGORIES)
    ckpt_dir = out_dir / "checkpoints" / "mvtec"
    summary_path = out_dir / "results" / "mvtec_15class_summary.json"
    summary: dict[str, object] = (
        json.loads(summary_path.read_text()) if summary_path.exists() else {}
    )

    if "dinomaly_unified_vits14" not in summary:
        t0 = time.perf_counter()
        tr_all = discover_mvtec_samples(mvtec_dir, MVTEC_CATEGORIES, "train")
        te_all = discover_mvtec_samples(mvtec_dir, MVTEC_CATEGORIES, "test")
        tr_x, _, _, _ = load_dataset_arrays(tr_all, 392, 392, False, False)
        te_x, te_m, te_y, te_c = load_dataset_arrays(te_all, 392, 392, False, True)
        model = DinomalyModel(DinomalyConfig(), pretrained=True)
        tr_info = train_dinomaly(
            model,
            tr_x,
            total_iters=10000,
            batch_size=batch_size,
            checkpoint_path=ckpt_dir / "dinomaly_unified_vits14.pt",
            save_every=2000,
            log_every=500,
        )
        sc, am = model.predict_tensors(te_x, batch_size=batch_size, compute_maps=True)
        assert am is not None
        summary["dinomaly_unified_vits14"] = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            **tr_info,
            **_eval_by_category(te_c, te_y, sc, te_m, am),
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
        summary["conformal_protocol_b_mvtec"] = _run_conformal_eval(
            fit_s,
            cal_s,
            te_all,
            ckpt_dir / "dinomaly_unified_protocol_b.pt",
            total_iters=6000,
            batch_size=batch_size,
            alphas=[0.05, 0.10],
        )
        _save_json(summary_path, summary)

    return summary


def run_visa_suite(data_root: Path, out_dir: Path, batch_size: int = 16) -> dict:
    visa_dir = data_root / "visa"
    download_visa(visa_dir)
    ckpt_dir = out_dir / "checkpoints" / "visa"
    summary_path = out_dir / "results" / "visa_12class_summary.json"
    summary: dict[str, object] = (
        json.loads(summary_path.read_text()) if summary_path.exists() else {}
    )

    if "dinomaly_unified_vits14" not in summary:
        t0 = time.perf_counter()
        tr_all = discover_visa_samples(visa_dir, VISA_CATEGORIES, "train")
        te_all = discover_visa_samples(visa_dir, VISA_CATEGORIES, "test")
        tr_x, _, _, _ = load_dataset_arrays(tr_all, 392, 392, False, False)
        te_x, te_m, te_y, te_c = load_dataset_arrays(te_all, 392, 392, False, True)
        model = DinomalyModel(DinomalyConfig(), pretrained=True)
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
        summary["dinomaly_unified_vits14"] = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            **tr_info,
            **_eval_by_category(te_c, te_y, sc, te_m, am),
        }
        _save_json(summary_path, summary)
        del model, tr_x, te_x, te_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "conformal_protocol_b_visa" not in summary:
        tr_all = discover_visa_samples(visa_dir, VISA_CATEGORIES, "train")
        te_all = discover_visa_samples(visa_dir, VISA_CATEGORIES, "test")
        fit_s, cal_s = split_normal_calibration(tr_all, cal_count=200, seed=42)
        summary["conformal_protocol_b_visa"] = _run_conformal_eval(
            fit_s,
            cal_s,
            te_all,
            ckpt_dir / "visa_dinomaly_protocol_b.pt",
            total_iters=8000,
            batch_size=batch_size,
            alphas=[0.01, 0.05, 0.10],
        )
        _save_json(summary_path, summary)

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

        row: dict[str, object] = {
            "pytorch_eager_fp32": benchmark_runner_latency(_eager_fp32, sample, _sync_cuda, 10, 50),
        }
        if compiled is not None:

            def _compiled_bf16(_x, t=sample_t):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return compiled(t)

            row["pytorch_compile_bf16"] = benchmark_runner_latency(
                _compiled_bf16, sample, _sync_cuda, 10, 50
            )

        onnx_path = out_dir / "exports" / f"dinomaly_vits14_b{bs}.onnx"
        export_dinomaly_onnx(model, onnx_path, batch_size=bs, opset_version=17)
        row["onnx_parity"] = verify_export_parity(
            model, OnnxAnomalyRunner(onnx_path), sample, max_abs_tol=1e-2
        )

        if torch.cuda.is_available():
            for prec, flag_kw in [("fp16", {"mixed_fp16": True}), ("bf16", {"mixed_bf16": True})]:
                onnx_p = out_dir / "exports" / f"dinomaly_vits14_b{bs}_{prec}.onnx"
                eng_p = out_dir / "exports" / f"dinomaly_vits14_b{bs}_{prec}.engine"
                export_dinomaly_onnx(model, onnx_p, batch_size=bs, opset_version=17, **flag_kw)
                build_tensorrt_engine(onnx_p, eng_p, precision=prec)
                runner = TensorRTAnomalyRunner(eng_p)
                row[f"trt_{prec}_parity"] = verify_export_parity(
                    model, runner, sample, max_abs_tol=1e-2
                )
                row[f"trt_{prec}_latency"] = benchmark_runner_latency(
                    lambda _x, t=sample_t, r=runner: r.run_cuda_tensor(t),
                    sample,
                    _sync_cuda,
                    15,
                    100,
                )

        report["batches"][str(bs)] = row

    _save_json(out_json, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/content/data"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stage", choices=["all", "mvtec", "visa", "tensorrt"], default="all")
    args = parser.parse_args()

    if args.stage in ("all", "mvtec"):
        run_mvtec_suite(args.data_root, args.out_dir, batch_size=args.batch_size)
    if args.stage in ("all", "visa"):
        run_visa_suite(args.data_root, args.out_dir, batch_size=args.batch_size)
    if args.stage in ("all", "tensorrt"):
        print(json.dumps(run_tensorrt_benchmark(args.out_dir), indent=2))


if __name__ == "__main__":
    main()
