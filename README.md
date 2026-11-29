# Bottle Defect Detection

Two-stage visual inspection pipeline for bottles on a conveyor line, running on Apple Silicon.

## Architecture

1. **Stage 1 (every frame):** CoreML FP16 `YOLO11s` + ByteTrack localizes and tracks bottles at ~42 FPS, with zone-gated per-track label stabilization (`TrackLabelStabilizer`) and a split-conformal abstention guard for known classes (`good`, `low_water`, `no_cap`, `no_label`).
2. **Stage 2 (once per crossing):** Clean-room **PatchCore** (Roth et al., CVPR 2022) fit on normal bottles only, with greedy coreset subsampling, CoreML FP16 Apple Neural Engine feature extraction, pixel-level anomaly heatmaps, and split-conformal calibration (Angelopoulos & Bates) to bound false-alarm rate at a target `alpha`.

## Benchmarks

Measured on an Apple M4 MacBook Air (16 GB). Full tables and reproduction commands live in `benchmarks/RESULTS_PATCHCORE.md` and `benchmarks/RESULTS.md`.

### MVTec AD `bottle` (209 normal train / 83 test)

| Config | Bank patches | Bank MB | Image AUROC | Pixel AUROC | PyTorch CPU p50 | CoreML FP16 + CPU k-NN p50 | Speedup vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wide_resnet50_2` (10% coreset) | 16,386 | 64.01 | 1.0000 | 0.9863 | 125.98 ms | 73.12 ms | 1.72x |
| `wide_resnet50_2` (1% coreset) | 1,639 | 6.40 | 1.0000 | 0.9856 | 80.99 ms | **14.47 ms** (69.1 FPS) | **5.60x** |
| `resnet18` (10% coreset) | 16,386 | 24.00 | 1.0000 | 0.9780 | 57.13 ms | 51.77 ms | 1.10x |
| `resnet18` (1% coreset) | 1,639 | 2.40 | 1.0000 | 0.9775 | 13.89 ms | **8.70 ms** (114.9 FPS) | **1.60x** |

Split-conformal calibration (`n_fit = 159`, `n_cal = 50`):
- `alpha = 0.05`: 100% defect recall (63/63) at 5% normal FAR (1/20) on both backbones.
- `alpha = 0.10`: 100% defect recall (63/63) at 10% normal FAR (2/20) on both backbones.

### Zero-shot Kirkland bottles (normal-only bank -> unseen defects)

Fit on 60 `good` crops, calibrated on 20 held-out `good` crops (`alpha = 0.10`), evaluated zero-shot on 20 unseen `good` + 183 unseen defect crops (`no_cap`, `no_label`, `low_water`):

| Backbone | `score_top_m` | Overall Unseen AUROC | `no_cap` | `no_label` | `low_water` | Good FAR (n=20) | Defect Recall (n=183) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wide_resnet50_2` | 1 | 0.8117 | 0.8770 | 0.7225 | 0.8339 | 0.05 | 0.3060 |
| `wide_resnet50_2` | 50 | **0.8929** | 0.9057 | 0.8542 | 0.9177 | 0.05 | 0.3279 |
| `resnet18` | 1 | 0.8314 | 0.8689 | 0.7975 | 0.8274 | 0.05 | 0.4098 |
| `resnet18` | 50 | 0.8541 | 0.8582 | 0.8458 | 0.8581 | 0.10 | 0.5410 |

Averaging the top 50 anomalous patches instead of the single worst patch adds +8.12 pts AUROC on `wide_resnet50_2` by filtering out background-corner noise.

### End-to-end video replay (`assets/video5.mov`, 924 frames)

- **42.1 FPS** end-to-end (21.97 s total)
- Stage 1 (`YOLO11s` CoreML FP16 + ByteTrack): **18.15 ms** p50, **21.77 ms** p95 (3.8x faster end-to-end than the 10.6 FPS PyTorch CPU baseline; ONNX CPU regressed to 94.08 ms)
- Stage 2 (`resnet18` CoreML FP16 ANE + CPU k-NN + heatmap): triggered once per crossing (5 calls, **22.94 ms** mean, ~0.5% of total runtime)
- Zone-gated `TrackLabelStabilizer` drops near-crossing class switches from **6 to 0**

## Layout

```
src/defect_detection/
  config.py                  DetectorConfig dataclass + yaml loader
  constants.py               shared constants and id helpers
  video.py                   FrameReader loop/restart helper
  anomaly/
    backbone.py              PatchFeatureExtractor (WRN50-2 / ResNet18) + CoreML FP16 export
    patchcore.py             PatchCore (greedy coreset, chunked k-NN, heatmaps)
    conformal.py             split-conformal calibration + AnomalyConformalGuard
    two_stage.py             TwoStageAnomalyInspector (crop, score, track cache, heatmap overlay)
  inference/engine.py        InferenceEngine (YOLO + ByteTrack)
  inspection/inspector.py    centerline counting, display ids, session state
  inspection/track_labels.py zone-gated per-track class stabilization
  inspection/coverage.py     split-conformal abstention guard
  inspection/pipeline.py     DetectionPipeline (Stage 1 + optional Stage 2 + sqlite logging)
  inspection/annotator.py    frame overlay drawing
  storage/database.py        thread-safe sqlite worker
  cli/detect.py              `defect-detect` entry point
  cli/db_utils.py            `defect-db` entry point
  gui/app.py                 `defect-gui` tkinter app
benchmarks/
  patchcore_mvtec.py         MVTec AD bottle Pareto sweep, CoreML latency, conformal calibration
  patchcore_kirkland.py      Kirkland zero-shot unseen defect benchmark
  patchcore_video.py         two-stage replay on assets/video5.mov
  RESULTS_PATCHCORE.md       PatchCore results and Apple Silicon notes
  RESULTS.md                 Stage-1 CoreML/ONNX and stabilization sweep
```

## Setup and usage

Requires Python >= 3.11.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev,export]"
pytest -q
```

Export Stage-1 CoreML model:

```bash
python benchmarks/export_models.py
```

Run PatchCore benchmarks (expects MVTec AD `bottle` in `dataset/mvtec/bottle` for the first script):

```bash
python benchmarks/patchcore_mvtec.py
python benchmarks/patchcore_kirkland.py
python benchmarks/patchcore_video.py
```

Run CLI or GUI:

```bash
defect-detect --source 0
defect-gui
defect-db export
```

Enable Stage-2 PatchCore in `DetectionPipeline` by setting `anomaly_bank`, `anomaly_conformal`, and optionally `anomaly_coreml_backbone` on `DetectorConfig` (or via YAML with `DetectorConfig.from_yaml`).

## Notes

- Fixed-camera vs handheld variance: PatchCore + split-conformal hits 100% defect recall at 5% FAR on MVTec AD `bottle`, vs 31% to 54% recall on handheld Kirkland photos where multi-background/angle variance is high and `n_cal = 20`.
- Domain shift: scoring `video5.mov` with a bank built from still `dataset/raw/good` photos flags `no_label` but misses `low_water` and `no_cap`; in deployment, fit and calibrate the bank on normal frames from the target camera.
- Latencies are measured after warmup on a fanless M4 Air; sustained load can throttle. Tkinter GUI polls at 30 ms (~33 FPS display cap).
