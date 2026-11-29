# Bottle Defect Detection

Two-stage visual inspection pipeline for bottles on a conveyor line, running on Apple Silicon.

## Why v2 exists

v1 trained a closed-set 4-class `YOLO11s` model (`good`, `low_water`, `no_cap`, `no_label`) on ~300 self-collected Kirkland bottle photos. That setup reaches 0.9950 mAP50 (0.9502 mAP50-95) on the 56-image local val split, but closed-set classification breaks in real inspection: any unseen defect (cracked glass, contamination, crushed bottle) or multi-defect combination gets forced into one of the 4 training labels.

v2 turns the pipeline into a two-stage open-set system:
1. **Stage 1 (every frame):** CoreML FP16 `YOLO11s` + ByteTrack localizes and tracks bottles at ~42 FPS, with zone-gated per-track class stabilization (`TrackLabelStabilizer`) and a split-conformal abstention guard for v1 labels.
2. **Stage 2 (once per bottle crossing):** Clean-room **PatchCore** (Roth et al., CVPR 2022) trained on normal (`good`) bottles only, with greedy coreset subsampling, CoreML FP16 Apple Neural Engine feature extraction, pixel-level anomaly heatmaps, and continuous-score **split-conformal calibration** (Angelopoulos & Bates) to bound normal false-alarm rate at a target `alpha`.

## Benchmark highlights

Measured on an Apple M4 MacBook Air (16 GB). Full tables and reproduction steps are in `benchmarks/RESULTS_PATCHCORE.md` (v2) and `benchmarks/RESULTS.md` (v1).

### MVTec AD `bottle` (standard academic benchmark, 209 normal train / 83 test)

| Config | Bank patches | Bank MB | Image AUROC | Pixel AUROC | PyTorch CPU p50 | CoreML FP16 + CPU k-NN p50 | Speedup vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wide_resnet50_2` (10% coreset) | 16,386 | 64.01 | 1.0000 | 0.9863 | 125.98 ms | 73.12 ms | 1.72x |
| `wide_resnet50_2` (1% coreset) | 1,639 | 6.40 | 1.0000 | 0.9856 | 80.99 ms | **14.47 ms** (69.1 FPS) | **5.60x** |
| `resnet18` (10% coreset) | 16,386 | 24.00 | 1.0000 | 0.9780 | 57.13 ms | 51.77 ms | 1.10x |
| `resnet18` (1% coreset) | 1,639 | 2.40 | 1.0000 | 0.9775 | 13.89 ms | **8.70 ms** (114.9 FPS) | **1.60x** |

With split-conformal calibration on MVTec AD `bottle` (`n_fit = 159`, `n_cal = 50`):
- At `alpha = 0.05`: both `wide_resnet50_2` and `resnet18` get **100% defect recall (63/63)** and **5% normal false-alarm rate (1/20)**.
- At `alpha = 0.10`: both get **100% defect recall (63/63)** and **10% normal false-alarm rate (2/20)**.

### Zero-shot transfer on Kirkland bottles (normal-only bank -> unseen defects)

Fit on 60 `good` crops only, calibrated on 20 held-out `good` crops (`alpha = 0.10`), tested zero-shot on 20 unseen `good` + 183 unseen defect crops (`no_cap`, `no_label`, `low_water`):

| Backbone | `score_top_m` | Overall Unseen AUROC | `no_cap` | `no_label` | `low_water` | Good FAR (n=20) | Defect Recall (n=183) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wide_resnet50_2` | 1 | 0.8117 | 0.8770 | 0.7225 | 0.8339 | 0.05 | 0.3060 |
| `wide_resnet50_2` | 50 | **0.8929** | 0.9057 | 0.8542 | 0.9177 | 0.05 | 0.3279 |
| `resnet18` | 1 | 0.8314 | 0.8689 | 0.7975 | 0.8274 | 0.05 | 0.4098 |
| `resnet18` | 50 | 0.8541 | 0.8582 | 0.8458 | 0.8581 | 0.10 | 0.5410 |

Averaging the top 50 anomalous patches instead of the single worst patch adds +8.12 pts AUROC on `wide_resnet50_2` by suppressing handheld background-corner outliers.

### End-to-end two-stage video replay (`assets/video5.mov`, 924 frames)

- **42.1 FPS** end-to-end (21.97 s total)
- Stage 1 (`YOLO11s` CoreML FP16 + ByteTrack): **18.15 ms** p50, **21.77 ms** p95
- Stage 2 (`resnet18` CoreML FP16 ANE + CPU k-NN + heatmap): triggered once per bottle crossing (5 calls, **22.94 ms** mean, ~0.5% of total runtime)

### v1 baseline highlights (closed-set YOLO11s)

- CoreML FP16 @640 runs at **40.3 FPS** end-to-end (3.8x over 10.6 FPS PyTorch CPU baseline; 16.15 ms vs 70.60 ms engine p50). ONNX CPU was slower than PyTorch CPU (94.08 ms) and documented as a negative result.
- Zone-gated `TrackLabelStabilizer` drops near-crossing class switches from **6 to 0** on `video5.mov`.
- Full v1 sweep details are in `benchmarks/RESULTS.md`.

## Project structure

```
src/defect_detection/
  config.py                 DetectorConfig dataclass + yaml loader
  constants.py              shared constants and id helpers
  video.py                  FrameReader loop/restart helper
  anomaly/
    backbone.py             PatchFeatureExtractor (WRN50-2 / ResNet18) + CoreML FP16 export
    patchcore.py            clean-room PatchCore (greedy coreset, chunked k-NN, heatmaps)
    conformal.py            split-conformal calibration + AnomalyConformalGuard
    two_stage.py            TwoStageAnomalyInspector (crop, score, track cache, heatmap overlay)
  inference/engine.py       InferenceEngine (YOLO + ByteTrack)
  inspection/inspector.py    centerline counting, display ids, session state
  inspection/track_labels.py zone-gated per-track class stabilization
  inspection/coverage.py     v1 split-conformal abstention guard
  inspection/pipeline.py     DetectionPipeline (Stage 1 + optional Stage 2 + sqlite logging)
  inspection/annotator.py    frame overlay drawing
  storage/database.py       thread-safe sqlite worker
  cli/detect.py             `defect-detect` entry point
  cli/db_utils.py           `defect-db` entry point
  gui/app.py                `defect-gui` tkinter app
benchmarks/
  patchcore_mvtec.py        MVTec AD bottle Pareto sweep, CoreML latency, conformal calibration
  patchcore_kirkland.py     Kirkland normal-only -> zero-shot unseen defect benchmark
  patchcore_video.py        end-to-end two-stage replay on assets/video5.mov
  RESULTS_PATCHCORE.md      v2 measured results and Apple Silicon engineering notes
  RESULTS.md                v1 CoreML/ONNX and stabilization sweep
```

## Setup and usage

Requires Python >= 3.11.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev,export]"
pytest -q
```

Build v1 CoreML Stage-1 model:

```bash
python benchmarks/export_models.py
```

Run v2 PatchCore benchmarks (requires MVTec AD `bottle` in `dataset/mvtec/bottle` for the first script):

```bash
python benchmarks/patchcore_mvtec.py
python benchmarks/patchcore_kirkland.py
python benchmarks/patchcore_video.py
```

Run the live app (CLI or GUI):

```bash
defect-detect --source 0
defect-gui
defect-db export
```

To enable Stage-2 PatchCore inside `DetectionPipeline`, set `anomaly_bank`, `anomaly_conformal`, and optionally `anomaly_coreml_backbone` on `DetectorConfig` (or in a YAML config passed to `DetectorConfig.from_yaml`).

## Limitations

- Fixed-camera industrial setup vs handheld data: PatchCore + split-conformal achieves 100% defect recall at 5% FAR on MVTec AD `bottle`, but drops to 31% to 54% recall on the handheld Kirkland photos because multi-background, multi-angle crops widen normal score variance and `n_cal = 20` is small.
- Domain shift across capture setups: scoring `video5.mov` with a memory bank built from still `dataset/raw/good` photos flags `no_label` but misses `low_water` and `no_cap` because lighting and camera geometry differ from the still photos. Real deployment requires fitting and calibrating the memory bank on normal frames from the target conveyor camera.
- Fanless thermal drift: Apple M4 Air latencies are measured after warmup; sustained load can throttle.
- Tkinter GUI polls at 30 ms (~33 FPS ceiling), below the ~42 FPS pipeline rate.
