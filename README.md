# Industrial Visual Anomaly Detection

A normal-only visual inspection pipeline for high-mix, fixed-camera setups where defect labels are unavailable or incomplete:

1. `defect-train`: fit a shared `Dinomaly` model (or `PatchCore` memory bank) on frozen `DINOv2` features from defect-free images (`--normal-dir` or a dataset root).
2. `defect-calibrate`: hold out a clean normal split to set a per-SKU pass/fail cutoff (`tau`) for a target false-alarm rate (`alpha`), with no defect labels.
3. `defect-export`: compile to static ONNX and strongly-typed NVIDIA TensorRT 11 (`bf16`), blocking deployment if output error against PyTorch FP32 exceeds `1e-2`.
4. `defect-inspect`: score new frames against each SKU's `tau`, write defect heatmaps, and alert on score drift (`--check-shift`).

Because proprietary factory imagery is not public, the benchmarks below evaluate this pipeline on MVTec AD and VisA as stand-in multi-SKU datasets.

![MVTec AD Bottle Defect Heatmaps](assets/defect_heatmaps.png)
*MVTec AD `bottle` test images run through `Dinomaly` with split-conformal calibration (`alpha=0.05`, a 5% target false-alarm rate, threshold `tau=0.142`). Columns show the raw input, ground-truth defect mask, anomaly heatmap, and final overlay with its pass/reject verdict.*

## How it works

Both models read 392x392 images through the same frozen `dinov2_vits14_reg` backbone (a 28x28 patch grid). `PatchCore` builds a k-NN memory bank from subsampled normal patches and scores new images by distance to the nearest stored patch. `Dinomaly` instead passes normal patch features through a noisy bottleneck (noise keeps the network from learning a trivial copy) and an 8-block linear-attention decoder, then flags regions the decoder fails to reconstruct. Because `Dinomaly` handles multiple object types in one network, a single model can cover all 15 MVTec AD categories at almost no accuracy cost compared with 15 per-class models.

A normal screw and a normal circuit board do not share the same anomaly score range, even inside one model. A single global cutoff ends up too loose for one product and too tight for another. To fix that without touching defect labels, `conformal.py` holds out a clean calibration split of normal images (`D_fit` for training, `D_cal` for calibration, `D_test` untouched) and computes a separate threshold `tau` per product (Mondrian split-conformal calibration).

For deployment, `export.py` writes static ONNX (Opset 17) and compiles strongly-typed TensorRT 11 engines (`bf16`, `fp16`, or `fp32`). An automated parity check compares the exported engine against PyTorch FP32 (`max_abs_error <= 1e-2`) before `defect-inspect` will run it.

## Benchmark results (NVIDIA A100-SXM4-40GB)

The tables below report image-level detection (`Image AUROC`), pixel-level localization (`Pixel AUROC` and `AUPRO@0.30`, per-region overlap up to 0.30 false-positive rate), and best image-level F1 (`F1-max`). `PatchCore` uses coreset subsampling (`1%` of normal patches per class, or a `30k`/`36k`-patch cap when unified). Full JSON logs are in `benchmarks/results/`.

### 1. MVTec AD (15 classes, 5,354 images)

| Model | Mode | Backbone | Image AUROC | Pixel AUROC | AUPRO@0.30 | F1-max |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `PatchCore` (1% bank) | Per-class (15 banks) | `wide_resnet50_2` | 0.9777 | 0.9811 | 0.9200 | 0.9757 |
| `PatchCore` (1% bank) | Per-class (15 banks) | `dinov2_vits14_reg` | 0.9821 | 0.9743 | 0.9413 | 0.9760 |
| `PatchCore` (30k bank) | Unified (1 bank) | `dinov2_vits14_reg` | 0.9672 | 0.9759 | 0.9479 | 0.9585 |
| `Dinomaly` | Per-class (15 models) | `dinov2_vits14_reg` | **0.9926** | **0.9851** | **0.9542** | **0.9842** |
| `Dinomaly` (10k iters) | Unified (1 model) | `dinov2_vits14_reg` | 0.9895 | 0.9832 | 0.9521 | 0.9838 |

Collapsing 15 separate `Dinomaly` models into one costs 0.31 points of Image AUROC, and the unified model still beats unified `PatchCore` by 2.23 points on Image AUROC and 0.42 points on AUPRO@0.30.

### 2. VisA (12 multi-instance classes, 10,821 images)

| Model | Mode | Backbone | Image AUROC | Pixel AUROC | AUPRO@0.30 | F1-max |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `PatchCore` (1% bank) | Per-class (12 banks) | `dinov2_vits14_reg` | **0.9740** | 0.9793 | 0.9050 | 0.9368 |
| `PatchCore` (36k bank) | Unified (1 bank) | `dinov2_vits14_reg` | 0.9426 | 0.9837 | 0.9242 | 0.9014 |
| `Dinomaly` (10k iters) | Unified (1 model) | `dinov2_vits14_reg` | 0.9687 | **0.9879** | **0.9447** | **0.9384** |

The gap over unified `PatchCore` is largest on busy, multi-part boards where a fixed memory bank runs out of coverage: `pcb2` jumps 12.64 points (to `0.9814` Image AUROC), `pcb3` jumps 9.20 points (`0.9772`), and `pcb4` jumps 5.75 points (`0.9915`). On MVTec AD, `cable` jumps 10.49 points (`0.9985`), and unified `Dinomaly` hits `1.0000` Image AUROC on 8 of 15 classes.

It still struggles in two predictable places. Small parts that rotate freely, like `macaroni2` (`0.8764` vs `0.9163` unified `PatchCore`) and `screw` (`0.9201`), lose signal in the image-level score even when pixel localization stays above `0.95` AUPRO@0.30. On `transistor`, reconstruction softens the edges of large missing components (`0.7636` vs `0.8133` AUPRO@0.30), even though it wins on Image AUROC (`0.9704` vs `0.9367`).

![Calibration and TensorRT Summary](assets/benchmark_summary.png)
*Left: defect recall for per-class (Mondrian) vs global (pooled) conformal thresholds across all five benchmark settings. Middle: empirical normal false-alarm rate against target `alpha` (green tracks target on i.i.d. VisA; orange shows the overshoot on MVTec AD). Right: batch-1 A100 forward-pass latency across runtimes, including the TensorRT FP16 `NaN` failure caught by the parity check.*

### 3. Split-conformal calibration: Mondrian vs Pooled (unified `Dinomaly`)

| Dataset (split) | Target `alpha` | Mondrian FAR | Mondrian Recall | Pooled FAR | Pooled Recall | Recall gain (Mondrian vs Pooled) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.01 | 0.0104 | 0.5342 | 0.0073 | 0.5450 | -1.08 pts |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.05 | 0.0426 | **0.8108** | 0.0426 | 0.7358 | **+7.50 pts** |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.10 | 0.0998 | **0.9108** | 0.1008 | 0.8042 | **+10.66 pts** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.05 | 0.1071 | **0.9452** | 0.1071 | 0.8975 | **+4.77 pts** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.10 | 0.1799 | **0.9666** | 0.1820 | 0.9189 | **+4.77 pts** |

On VisA (`1cls.csv`, i.i.d. splits with 200 calibration images per class), the empirical false-alarm rate lands right on `alpha` (`0.0104`, `0.0426`, `0.0998`), and per-class thresholds add 7.50 to 10.66 points of recall over a pooled cutoff at `alpha >= 0.05`. At `alpha=0.01`, Mondrian loses 1.08 points because 200 images only leave 2 tail samples per class to estimate the 99th percentile.

MVTec AD does not hold the target. The empirical false-alarm rate reaches `0.1071` at `alpha=0.05` (2.1x target), though Mondrian still adds 4.77 points of recall at the same false-alarm rate. Calibration images come from `train/good` and evaluation normals from `test/good`, so the likely cause is a capture difference between those splits that breaks the i.i.d. assumption; this has not been tested directly. To monitor score shift on a live line without defect labels, the saved conformal artifact stores its reference `cal_scores` distribution. Passing `--check-shift` to `defect-inspect` runs a two-sample Kolmogorov-Smirnov test (`p < 0.01`) to alert an operator. Because a score-distribution shift alone cannot separate camera or lighting drift from a sudden burst of real defects, recalibration is not automatic: once an operator confirms the shift is benign and verifies fresh normal frames, `recalibrate_rolling_window` in `conformal.py` refits `tau`.

### 4. CUDA inference & TensorRT 11 deployment (unified `Dinomaly`, `392x392`)

Timings below measure the on-device GPU forward pass (`forward_anomaly_grid`) only, excluding image decode, resize/normalize, host-device copies, and heatmap smoothing.

| Runtime (NVIDIA A100-SXM4-40GB) | Batch 1 p50 | Batch 1 img/s | Batch 8 p50 | Batch 8 img/s | Size | Parity vs PyTorch FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch Eager (`fp32`) | 14.29 ms | 70.0 | 44.80 ms | 178.6 | - | baseline |
| PyTorch Eager (`bf16`) | 20.57 ms | 48.6 | 21.67 ms | 369.2 | - | - |
| PyTorch `torch.compile` (`bf16`) | 6.08 ms | 164.5 | 10.29 ms | 777.7 | - | - |
| ONNX Opset 17 (`fp32`) | - | - | - | - | 128.53 MB | PASS (`grid_max_diff=1.4e-4`) |
| TensorRT 11 (`fp16`, 531/1977 FP32 layers) | 2.40 ms | 416.2 | 6.30 ms | 1,269.7 | 72.53 MB | **FAIL (`NaN`)** |
| **TensorRT 11 (`bf16`, 531/1977 FP32 layers)** | **1.99 ms** | **503.7** | **6.96 ms** | **1,150.1** | **73.05 MB** | **PASS (`grid_max_diff=0.0020`, `mse=2.5e-7`)** |

TensorRT `FP16` looks fast on paper at 2.40 ms, but the parity check caught it producing `NaN`, even with 531 of 1,977 layers (normalization, attention, and reductions) forced to FP32. The likely cause is an activation exceeding FP16's `65,504` maximum, though activation magnitudes were not measured. Switching to strongly-typed `BF16`, which keeps FP32's exponent range, passes parity and finishes in 1.99 ms p50 at batch 1 (`7.18x` faster than Eager FP32 and `3.06x` faster than `torch.compile`) and 1,150.1 img/s at batch 8 (`6.44x` over Eager).

The GPU kernel is not the end-to-end bottleneck. A local profile of a 900x900 MVTec `bottle` PNG on an Apple M4 Air (`benchmarks/results/mvtec_bottle_mps.json`) takes `107.24 ms` p50 (`136.16 ms` p99): `16.42 ms` PNG decode (`cv2.imdecode`), `7.48 ms` resize/normalize, `79.95 ms` MPS forward pass, and `2.49 ms` upsample/blur. CPU pre- and post-processing alone (`26.39 ms`) takes roughly 13x longer than the `1.99 ms` A100 TensorRT kernel, so L4, T4, or Jetson deployments need GPU-side decode and preprocessing (such as nvJPEG/DALI and GPU Gaussian blur) to actually see that speedup.

## Scope and tradeoffs

- This is a standalone reference implementation built to control the strongly-typed TensorRT 11 `BF16` export and parity path directly, instead of wrapping `anomalib`.
- On a single-product batch line, isolated per-SKU models are safer and swap in milliseconds. A unified model with per-SKU `tau` values only makes sense on high-mix lines or multi-camera edge boxes where SKU metadata comes from the PLC or scanner and keeping dozens of separate TensorRT engines in VRAM is the bottleneck. Without SKU IDs on an unsorted stream, Mondrian falls back to the pooled cutoff.
- Beating a pooled cutoff only shows that unified anomaly scores are uncalibrated across classes. Against a naive per-class percentile at `n=200` (`alpha=0.05`), split-conformal shifts the cutoff by one rank (`191` vs `190`) to add a finite-sample coverage guarantee and a feasibility guard (`n >= 19` for `alpha=0.05`; at `n=20`, `tau` pins to the sample maximum with wide variance). The saved benchmark JSONs record aggregate FAR only, not worst-case per-class FAR, and the MVTec overshoot has not yet been separated into capture shift vs `D_fit`/`D_cal` near-duplicate overlap.
- Because `--check-shift` only sees anomaly scores, relying on manual review before calling `recalibrate_rolling_window` reintroduces labeling overhead; a live line needs input-side checks (exposure/focus telemetry or golden-part runs) to separate drift from defect bursts.
- The `1.99 ms` figure measures an A100 forward pass only, not end-to-end p95/p99 latency on edge hardware (L4, T4, or Jetson). In addition, resizing 2,000-5,000 px camera frames to `392x392` (`28x28` patches) will miss sub-millimeter defects without tiled or two-stage inference.

## Setup and usage

Requires Python >= 3.11.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev,export]"
pytest -q
```

Download MVTec AD or VisA into `dataset/` (or pass `--normal-dir path/to/normal_images` to train on your own folder), then run the CLI:

```bash
# 1. Train unified or per-class model
defect-train --model dinomaly --dataset mvtec --data-root dataset/mvtec --categories bottle --cal-fraction 0.5 --iters 500 --out artifacts/bottle.pt

# 2. Calibrate split-conformal pass/fail threshold
defect-calibrate --model-type dinomaly --checkpoint artifacts/bottle.pt --dataset mvtec --data-root dataset/mvtec --categories bottle --cal-fraction 0.5 --alpha 0.05 --out artifacts/bottle_conformal.json

# 3. Export to ONNX + TensorRT 11 BF16 with parity check
defect-export --checkpoint artifacts/bottle.pt --precision bf16 --onnx-out artifacts/bottle_b1.onnx --engine-out artifacts/bottle_b1_bf16.engine

# 4. Evaluate accuracy and conformal metrics
defect-bench --model-type dinomaly --checkpoint artifacts/bottle.pt --dataset mvtec --data-root dataset/mvtec --categories bottle --conformal artifacts/bottle_conformal.json

# 5. Inspect images, monitor score shift, and save defect heatmaps
defect-inspect --backend tensorrt --checkpoint artifacts/bottle_b1_bf16.engine --input-dir path/to/images --conformal artifacts/bottle_conformal.json --check-shift --heatmap-dir artifacts/heatmaps
```

Use `--backend pytorch` (default) or `--backend onnx` in `defect-inspect` when running without TensorRT.

## Layout

```text
src/defect_detection/
  datasets.py        MVTec AD and VisA (split_csv/1cls.csv, mask > 0) loaders
  backbones.py       dinov2_vits14_reg, wide_resnet50_2, resnet18 feature extractors
  conformal.py       pooled and Mondrian split-conformal calibration + guards
  export.py          ONNX Opset 17 export, TensorRT 10/11 builder, parity + latency harness
  metrics.py         Image AUROC, Pixel AUROC, AUPRO@0.30, F1-max
  cli.py             defect-train, defect-calibrate, defect-export, defect-bench, defect-inspect
  models/
    patchcore.py     PatchCore (coreset, stratified unified coreset, chunked k-NN, .npz I/O)
    dinomaly.py      Dinomaly (noisy bottleneck, FP32-safe LinearAttention2, StableAdamW, .pt I/O)
training/
  run_benchmarks.py       resumable 27-class MVTec AD + VisA + TensorRT benchmark runner
  colab_benchmarks.ipynb  Colab A100/L4 launcher
  README.md               Colab launch instructions
```
