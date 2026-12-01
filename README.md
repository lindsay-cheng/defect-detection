# Industrial Visual Anomaly Detection

Factories run dozens of product lines, and real defects are too rare and unpredictable to label in advance. Instead of collecting photos of every possible scratch, crack, or missing part, these models learn what a normal product looks like and flag anything that deviates.

- **One model, 27 products:** Unified `Dinomaly` replaces 15 to 27 separate per-product models (`0.9895` Image AUROC on MVTec AD, `0.9687` on VisA).
- **Zero-defect pass/fail cutoffs:** Per-product (Mondrian) conformal calibration sets reliable thresholds using only normal images, adding `+4.77` to `+10.66` points of defect recall over a global cutoff at the same false-alarm budget.
- **1.99 ms GPU inference:** Strongly-typed TensorRT 11 `BF16` runs `7.18x` faster than PyTorch Eager FP32 (`503.7 img/s` at batch 1) while avoiding an FP16 `NaN` overflow caught by the export parity gate.

![MVTec AD Bottle Defect Heatmaps](assets/defect_heatmaps.png)

## How the pipeline works

1. **Learn normal (`models/dinomaly.py`, `models/patchcore.py`):** Both models extract patch features from a frozen `DINOv2` backbone (`dinov2_vits14_reg`, `392x392` input, `28x28` grid). `PatchCore` stores subsampled normal patches in a k-NN memory bank and scores anomalies by distance. `Dinomaly` feeds normal patches through a noisy bottleneck (noise that prevents trivial identity copying) and an 8-block linear-attention decoder, flagging areas it fails to reconstruct.
2. **Calibrate pass/fail cutoffs (`conformal.py`):** A single unified model outputs different score scales for different products (a normal screw does not score like a normal circuit board). Holding out clean normal images (`D_fit` for training, `D_cal` for calibration, keeping `D_test` untouched) lets us set a separate threshold `tau` per product via Mondrian split-conformal calibration, keeping false alarms near target `alpha`.
3. **Compile for GPU (`export.py`, `cli.py`):** Exports `Dinomaly` to static ONNX (Opset 17) and strongly-typed TensorRT 11 engines (`bf16`, `fp16`, or `fp32`), gated by an automated `1e-2` parity check against PyTorch FP32 before `defect-inspect` runs it.

## Benchmark results (NVIDIA A100-SXM4-40GB)

Scored on image detection (`Image AUROC`), pixel localization (`Pixel AUROC` and `AUPRO@0.30`, per-region overlap up to 0.30 FPR), and best image F1 (`F1-max`). `PatchCore` banks use coreset subsampling (`1%` of normal patches per class, or a `30k`/`36k`-patch unified cap). Raw JSONs live in `benchmarks/results/`.

### 1. MVTec AD (15 classes, 5,354 images)

| Model | Mode | Backbone | Image AUROC | Pixel AUROC | AUPRO@0.30 | F1-max |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `PatchCore` (1% bank) | Per-class (15 banks) | `wide_resnet50_2` | 0.9777 | 0.9811 | 0.9200 | 0.9757 |
| `PatchCore` (1% bank) | Per-class (15 banks) | `dinov2_vits14_reg` | 0.9821 | 0.9743 | 0.9413 | 0.9760 |
| `PatchCore` (30k bank) | Unified (1 bank) | `dinov2_vits14_reg` | 0.9672 | 0.9759 | 0.9479 | 0.9585 |
| `Dinomaly` | Per-class (15 models) | `dinov2_vits14_reg` | **0.9926** | **0.9851** | **0.9542** | **0.9842** |
| `Dinomaly` (10k iters) | Unified (1 model) | `dinov2_vits14_reg` | 0.9895 | 0.9832 | 0.9521 | 0.9838 |

One unified `Dinomaly` model stays within `0.31` points of 15 separate per-class models on Image AUROC, and beats unified `PatchCore` by `2.23` points on Image AUROC and `0.42` points on AUPRO@0.30.

### 2. VisA (12 multi-instance classes, 10,821 images)

| Model | Mode | Backbone | Image AUROC | Pixel AUROC | AUPRO@0.30 | F1-max |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `PatchCore` (1% bank) | Per-class (12 banks) | `dinov2_vits14_reg` | **0.9740** | 0.9793 | 0.9050 | 0.9368 |
| `PatchCore` (36k bank) | Unified (1 bank) | `dinov2_vits14_reg` | 0.9426 | 0.9837 | 0.9242 | 0.9014 |
| `Dinomaly` (10k iters) | Unified (1 model) | `dinov2_vits14_reg` | 0.9687 | **0.9879** | **0.9447** | **0.9384** |

- **Where unified `Dinomaly` wins:** Complex multi-part boards where a fixed memory bank loses coverage (`pcb2` `+12.64` pts to `0.9814` Image AUROC, `cable` `+10.49` pts to `0.9985`, `pcb3` `+9.20` pts to `0.9772`, `pcb4` `+5.75` pts to `0.9915`). Hits `1.0000` Image AUROC on 8 of 15 MVTec classes.
- **Hardest categories:** Small, pose-variable parts like `macaroni2` (`0.8764` vs `0.9163` unified `PatchCore`) and `screw` (`0.9201` Image AUROC) lose contrast in the image score, though pixel localization stays high (`0.9554` and `0.9626` AUPRO@0.30). On `transistor`, reconstruction blurs large missing-component edges (`0.7636` vs `0.8133` AUPRO@0.30) even while winning Image AUROC (`0.9704` vs `0.9367`).

![Calibration and TensorRT Summary](assets/benchmark_summary.png)

### 3. Split-conformal calibration: Mondrian vs Pooled (unified `Dinomaly`)

| Dataset (split) | Target `alpha` | Mondrian FAR | Mondrian Recall | Pooled FAR | Pooled Recall | Recall gain (Mondrian vs Pooled) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.01 | 0.0104 | 0.5342 | 0.0073 | 0.5450 | -1.08 pts |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.05 | 0.0426 | **0.8108** | 0.0426 | 0.7358 | **+7.50 pts** |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.10 | 0.0998 | **0.9108** | 0.1008 | 0.8042 | **+10.66 pts** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.05 | 0.1071 | **0.9452** | 0.1071 | 0.8975 | **+4.77 pts** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.10 | 0.1799 | **0.9666** | 0.1820 | 0.9189 | **+4.77 pts** |

- **Clean i.i.d. split (VisA `1cls.csv`):** False alarms track `alpha` closely (`0.0104`, `0.0426`, `0.0998`), and Mondrian adds `+7.50` to `+10.66` points of recall over a single global (pooled) cutoff at `alpha >= 0.05`. At `alpha=0.01`, Mondrian trails slightly (`-1.08` pts) because 200 calibration images leave only 2 tail samples per class.
- **Capture shift (MVTec AD `50/50` split of `train/good`):** Minor lighting and camera shift between `train/good` and `test/good` pushes empirical FAR above target (`0.1071` at `0.05`, `2.1x` target), yet Mondrian still gains `+4.77` points of recall at the same false-alarm rate.
- **Production drift guard (`conformal.py`):** Guards persist their reference `cal_scores` distribution. Running `defect-inspect --check-shift` executes a two-sample Kolmogorov-Smirnov test (`p < 0.01`) and updates the threshold `tau` via `recalibrate_rolling_window` on verified normal frames without labeled defects.

### 4. CUDA inference & TensorRT 11 deployment (unified `Dinomaly`, `392x392`)

Kernel-only latency (`forward_anomaly_grid`), excluding image decode, resize/normalize, host-device copies, and heatmap smoothing:

| Runtime (NVIDIA A100-SXM4-40GB) | Batch 1 p50 | Batch 1 img/s | Batch 8 p50 | Batch 8 img/s | Size | Parity vs PyTorch FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch Eager (`fp32`) | 14.29 ms | 70.0 | 44.80 ms | 178.6 | - | baseline |
| PyTorch Eager (`bf16`) | 20.57 ms | 48.6 | 21.67 ms | 369.2 | - | - |
| PyTorch `torch.compile` (`bf16`) | 6.08 ms | 164.5 | 10.29 ms | 777.7 | - | - |
| ONNX Opset 17 (`fp32`) | - | - | - | - | 128.53 MB | PASS (`grid_max_diff=1.4e-4`) |
| TensorRT 11 (`fp16`, 531/1977 FP32 layers) | 2.40 ms | 416.2 | 6.30 ms | 1,269.7 | 72.53 MB | **FAIL (`NaN`)** |
| **TensorRT 11 (`bf16`, 531/1977 FP32 layers)** | **1.99 ms** | **503.7** | **6.96 ms** | **1,150.1** | **73.05 MB** | **PASS (`grid_max_diff=0.0020`, `mse=2.5e-7`)** |

- **Why `BF16` and not `FP16`:** DINOv2 register-token activations spike past FP16's `65,504` ceiling and overflow to `NaN` in TensorRT. Our `1e-2` parity gate caught that immediately. Strongly-typed `BF16` (explicitly locking sensitive layers, leaving 531/1977 layers in FP32) preserves FP32's exponent range, passes parity, and hits `1.99 ms` p50 at batch 1 (`7.18x` over Eager FP32, `3.06x` over `torch.compile`) and `1,150.1 img/s` at batch 8 (`6.44x` over Eager).
- **Watch the CPU bottleneck:** Full end-to-end GPU latency is not yet benchmarked on A100, but a local 900x900 MVTec `bottle` PNG profile on an Apple M4 Air (`benchmarks/results/mvtec_bottle_mps.json`) measures `107.24 ms` p50 (`136.16 ms` p99): `16.42 ms` PNG decode (`cv2.imdecode`), `7.48 ms` resize/normalize, `79.95 ms` MPS forward pass, and `2.49 ms` upsample/blur. Because CPU pre- and post-processing (`26.39 ms`) takes ~13x longer than the `1.99 ms` A100 TensorRT kernel, production L4, T4, or Jetson deployments should move decode and preprocessing onto the GPU (such as nvJPEG/DALI and GPU Gaussian blur).

## Setup and usage

Requires Python >= 3.11.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev,export]"
pytest -q
```

Download MVTec AD or VisA into `dataset/` (or pass `--normal-dir path/to/normal_images` to train on your own folder), then run the five-step CLI:

```bash
# 1. Train unified or per-class model
defect-train --model dinomaly --dataset mvtec --data-root dataset/mvtec --categories bottle --cal-fraction 0.5 --iters 500 --out artifacts/bottle.pt

# 2. Calibrate split-conformal pass/fail threshold
defect-calibrate --model-type dinomaly --checkpoint artifacts/bottle.pt --dataset mvtec --data-root dataset/mvtec --categories bottle --cal-fraction 0.5 --alpha 0.05 --out artifacts/bottle_conformal.json

# 3. Export to ONNX + TensorRT 11 BF16 with parity gate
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
