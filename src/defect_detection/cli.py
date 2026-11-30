from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from defect_detection.backbones import BACKBONE_SPECS, DINOV2_TIMM_NAMES
from defect_detection.conformal import (
    AnomalyConformalGuard,
    MondrianConformalGuard,
    calibrate_split_conformal,
    evaluate_conformal_guard,
)
from defect_detection.datasets import (
    MVTEC_CATEGORIES,
    VISA_CATEGORIES,
    discover_folder_samples,
    discover_mvtec_samples,
    discover_visa_samples,
    load_dataset_arrays,
    split_normal_calibration,
)
from defect_detection.export import (
    OnnxAnomalyRunner,
    TensorRTAnomalyRunner,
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


def _dataset_transform_params(backbone: str) -> tuple[int, int, bool]:
    spec = BACKBONE_SPECS[backbone]
    return spec.default_image_size, spec.default_image_size, False


def _discover_samples(
    dataset_name: str,
    data_root: Path | None,
    normal_dir: Path | None,
    categories: list[str] | None,
    split: str,
):
    if normal_dir is not None:
        return discover_folder_samples(normal_dir, category="custom", label=0)
    if data_root is None:
        raise ValueError("Provide either --data-root or --normal-dir")
    if dataset_name == "mvtec":
        cats = categories if categories else list(MVTEC_CATEGORIES)
        return discover_mvtec_samples(data_root, categories=cats, split=split)
    if dataset_name == "visa":
        cats = categories if categories else list(VISA_CATEGORIES)
        return discover_visa_samples(data_root, categories=cats, split=split)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def _overlay_heatmap(
    image_bgr: np.ndarray, anomaly_map: np.ndarray, alpha: float = 0.45
) -> np.ndarray:
    resized = cv2.resize(
        anomaly_map.astype(np.float32),
        (image_bgr.shape[1], image_bgr.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    lo = float(resized.min())
    hi = float(resized.max())
    norm = (resized - lo) / max(hi - lo, 1e-6)
    colored = cv2.applyColorMap(np.clip(norm * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(image_bgr, 1.0 - alpha, colored, alpha, 0.0)


def train_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="defect-train")
    parser.add_argument("--model", choices=["patchcore", "dinomaly"], required=True)
    parser.add_argument("--backbone", choices=list(BACKBONE_SPECS), default="dinov2_vits14_reg")
    parser.add_argument("--dataset", choices=["mvtec", "visa", "custom"], default="mvtec")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--normal-dir", type=Path, default=None)
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--cal-fraction", type=float, default=None)
    parser.add_argument("--cal-count", type=int, default=None)
    parser.add_argument("--unified", action="store_true")
    parser.add_argument("--coreset-ratio", type=float, default=0.01)
    parser.add_argument("--max-unified-bank", type=int, default=30000)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    pretrained = not args.no_pretrained

    if args.model == "dinomaly" and args.backbone not in DINOV2_TIMM_NAMES:
        raise ValueError(f"Dinomaly requires a DINOv2 backbone, got: {args.backbone}")

    resize_size, image_size, center_crop = _dataset_transform_params(args.backbone)
    samples = _discover_samples(
        args.dataset, args.data_root, args.normal_dir, args.categories, "train"
    )
    if args.cal_fraction is not None or args.cal_count is not None:
        samples, _ = split_normal_calibration(
            samples, cal_fraction=args.cal_fraction, cal_count=args.cal_count
        )
    train_x, _, _, cats = load_dataset_arrays(
        samples,
        resize_size=resize_size,
        image_size=image_size,
        center_crop=center_crop,
        verify_anomaly_masks=False,
    )

    if args.model == "patchcore":
        cfg = PatchCoreConfig(
            backbone_name=args.backbone,
            resize_size=resize_size,
            image_size=image_size,
            center_crop=center_crop,
            coreset_ratio=args.coreset_ratio,
            max_unified_bank=args.max_unified_bank,
        )
        model = PatchCoreModel(config=cfg, pretrained=pretrained, device=args.device)
        if args.unified and len(set(cats)) > 1:
            by_cat: dict[str, list[int]] = {}
            for i, c in enumerate(cats):
                by_cat.setdefault(c, []).append(i)
            tensors_by_cat = {c: train_x[idxs] for c, idxs in by_cat.items()}
            bank_n = model.fit_stratified_from_tensors(tensors_by_cat, batch_size=args.batch_size)
        else:
            bank_n = model.fit_from_tensors(train_x, batch_size=args.batch_size)
        model.save(args.out)
        print(json.dumps({"model": "patchcore", "bank_patches": bank_n, "saved": str(args.out)}))
    else:
        cfg = DinomalyConfig(
            backbone_name=args.backbone,
            resize_size=resize_size,
            image_size=image_size,
            center_crop=center_crop,
        )
        model = DinomalyModel(config=cfg, pretrained=pretrained, device=args.device)
        stats = train_dinomaly(
            model,
            train_x,
            total_iters=args.iters,
            batch_size=args.batch_size,
            checkpoint_path=args.out,
        )
        print(json.dumps({"model": "dinomaly", "saved": str(args.out), **stats}))


def calibrate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="defect-calibrate")
    parser.add_argument("--model-type", choices=["patchcore", "dinomaly"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=["mvtec", "visa", "custom"], default="mvtec")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--normal-dir", type=Path, default=None)
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--cal-fraction", type=float, default=None)
    parser.add_argument("--cal-count", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--mondrian", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    pretrained = not args.no_pretrained

    if args.model_type == "patchcore":
        model = PatchCoreModel.load(args.checkpoint, pretrained=pretrained, device=args.device)
    else:
        model = DinomalyModel.load(args.checkpoint, pretrained=pretrained, device=args.device)

    samples = _discover_samples(
        args.dataset, args.data_root, args.normal_dir, args.categories, "train"
    )
    if args.cal_fraction is not None or args.cal_count is not None:
        _, samples = split_normal_calibration(
            samples, cal_fraction=args.cal_fraction, cal_count=args.cal_count
        )

    cal_x, _, _, cats = load_dataset_arrays(
        samples,
        resize_size=model.config.resize_size,
        image_size=model.config.image_size,
        center_crop=model.config.center_crop,
        verify_anomaly_masks=False,
    )
    scores, _ = model.predict_tensors(cal_x, batch_size=args.batch_size, compute_maps=False)

    if args.mondrian:
        by_cat: dict[str, list[float]] = {}
        for s, c in zip(scores.tolist(), cats, strict=True):
            by_cat.setdefault(c, []).append(float(s))
        guard, _, pooled_res = MondrianConformalGuard.fit(
            {c: np.asarray(v, dtype=np.float64) for c, v in by_cat.items()},
            alpha=args.alpha,
        )
        guard.save_json(args.out)
        print(
            json.dumps(
                {
                    "mode": "mondrian",
                    "alpha": args.alpha,
                    "categories": len(by_cat),
                    "pooled_tau": pooled_res.tau,
                    "saved": str(args.out),
                }
            )
        )
    else:
        res = calibrate_split_conformal(scores, alpha=args.alpha)
        guard = AnomalyConformalGuard.from_calibration(res, cal_scores=scores)
        guard.save_json(args.out)
        print(
            json.dumps(
                {"mode": "pooled", "tau": res.tau, "n_cal": res.n_cal, "saved": str(args.out)}
            )
        )


def export_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="defect-export")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--onnx-out", type=Path, required=True)
    parser.add_argument("--engine-out", type=Path, default=None)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args(argv)

    model = DinomalyModel.load(
        args.checkpoint, pretrained=not args.no_pretrained, device=args.device
    )
    onnx_path = export_dinomaly_onnx(
        model,
        args.onnx_out,
        batch_size=args.batch_size,
        opset_version=args.opset,
        mixed_fp16=args.precision == "fp16",
        mixed_bf16=args.precision == "bf16",
    )
    rng = np.random.default_rng(0)
    sample = rng.standard_normal(
        (args.batch_size, 3, model.config.image_size, model.config.image_size)
    ).astype(np.float32)

    onnx_runner = OnnxAnomalyRunner(onnx_path)
    onnx_parity = verify_export_parity(model, onnx_runner, sample, max_abs_tol=1e-2)
    payload: dict[str, object] = {
        "precision": args.precision,
        "onnx_path": str(onnx_path),
        "onnx_parity": onnx_parity,
    }
    parity_ok = bool(onnx_parity["passed"])

    if args.engine_out is not None:
        eng_path, layer_stats = build_tensorrt_engine(
            onnx_path, args.engine_out, precision=args.precision
        )
        trt_runner = TensorRTAnomalyRunner(eng_path)
        trt_parity = verify_export_parity(model, trt_runner, sample, max_abs_tol=1e-2)
        trt_lat = benchmark_runner_latency(trt_runner, sample, warmup=10, iters=50)
        payload["engine_path"] = str(eng_path)
        payload["trt_layers"] = layer_stats
        payload["trt_parity"] = trt_parity
        payload["trt_latency"] = trt_lat
        parity_ok = parity_ok and bool(trt_parity["passed"])

    print(json.dumps(payload, indent=2))
    if not parity_ok:
        raise SystemExit(1)


def bench_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="defect-bench")
    parser.add_argument("--model-type", choices=["patchcore", "dinomaly"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=["mvtec", "visa"], default="mvtec")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--conformal", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-pro", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    pretrained = not args.no_pretrained

    if args.model_type == "patchcore":
        model = PatchCoreModel.load(args.checkpoint, pretrained=pretrained, device=args.device)
    else:
        model = DinomalyModel.load(args.checkpoint, pretrained=pretrained, device=args.device)

    samples = _discover_samples(args.dataset, args.data_root, None, args.categories, "test")
    test_x, test_m, test_y, cats = load_dataset_arrays(
        samples,
        resize_size=model.config.resize_size,
        image_size=model.config.image_size,
        center_crop=model.config.center_crop,
        verify_anomaly_masks=True,
    )
    scores, amaps = model.predict_tensors(test_x, batch_size=args.batch_size, compute_maps=True)
    metrics = evaluate_anomaly_predictions(
        test_y, scores, test_m, amaps, compute_pro=not args.no_pro
    )
    payload: dict[str, object] = {"overall": metrics}

    if args.conformal is not None:
        raw = json.loads(args.conformal.read_text())
        if raw.get("mode") == "mondrian":
            guard = MondrianConformalGuard.from_json(args.conformal)
            payload["conformal"] = evaluate_conformal_guard(guard, test_y, scores, categories=cats)
        else:
            guard = AnomalyConformalGuard.from_json(args.conformal)
            if guard is None:
                raise ValueError(f"Invalid conformal guard file: {args.conformal}")
            payload["conformal"] = evaluate_conformal_guard(guard, test_y, scores)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


def inspect_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="defect-inspect")
    parser.add_argument("--backend", choices=["pytorch", "onnx", "tensorrt"], default="pytorch")
    parser.add_argument("--model-type", choices=["patchcore", "dinomaly"], default="dinomaly")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--conformal", type=Path, default=None)
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--heatmap-dir", type=Path, default=None)
    parser.add_argument("--check-shift", action="store_true")
    parser.add_argument("--image-size", type=int, default=392)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args(argv)
    pretrained = not args.no_pretrained

    if args.backend == "onnx":
        runner = OnnxAnomalyRunner(args.checkpoint)
    elif args.backend == "tensorrt":
        runner = TensorRTAnomalyRunner(args.checkpoint)
    elif args.model_type == "patchcore":
        runner = PatchCoreModel.load(args.checkpoint, pretrained=pretrained, device=args.device)
    else:
        runner = DinomalyModel.load(args.checkpoint, pretrained=pretrained, device=args.device)

    guard = None
    if args.conformal is not None:
        raw = json.loads(args.conformal.read_text())
        if raw.get("mode") == "mondrian":
            guard = MondrianConformalGuard.from_json(args.conformal)
        else:
            guard = AnomalyConformalGuard.from_json(args.conformal)

    samples = discover_folder_samples(args.input_dir, category=args.category or "custom", label=0)
    if args.heatmap_dir is not None:
        args.heatmap_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sample in samples:
        img = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        if args.backend in ("onnx", "tensorrt"):
            pred = runner.predict_bgr(
                img,
                image_size=args.image_size,
                compute_map=args.heatmap_dir is not None,
            )
        else:
            pred = runner.predict_bgr(img, compute_map=args.heatmap_dir is not None)
        verdict = "uncalibrated"
        used_fallback = False
        if isinstance(guard, MondrianConformalGuard):
            verdict = guard.verdict(pred.image_score, args.category)
            used_fallback = args.category is None or args.category not in guard.per_category
        elif isinstance(guard, AnomalyConformalGuard):
            verdict = guard.verdict(pred.image_score)
        if args.heatmap_dir is not None and pred.anomaly_map.size > 0:
            overlay = _overlay_heatmap(img, pred.anomaly_map)
            cv2.imwrite(str(args.heatmap_dir / f"{sample.image_path.stem}_heatmap.png"), overlay)
        row: dict[str, object] = {
            "image": sample.image_path.name,
            "score": round(pred.image_score, 4),
            "verdict": verdict,
        }
        if used_fallback:
            row["threshold_source"] = "pooled_fallback"
        rows.append(row)
    if args.check_shift and guard is not None and rows:
        batch_scores = np.array([float(r["score"]) for r in rows], dtype=np.float64)
        if isinstance(guard, MondrianConformalGuard):
            shift = guard.check_shift(batch_scores, category=args.category)
        else:
            shift = guard.check_shift(batch_scores)
        print(json.dumps({"predictions": rows, "shift_check": asdict(shift)}, indent=2))
    else:
        print(json.dumps(rows, indent=2))
