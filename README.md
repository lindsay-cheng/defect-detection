# Industrial Visual Anomaly Detection

Factories inspect dozens of product types on the same line, but real defects are rare and unpredictable. You cannot collect labeled photos of every possible scratch, crack, or missing part in advance. Models have to learn what a normal product looks like and flag anything that deviates.

This project trains and benchmarks normal-only visual inspection models in PyTorch, calibrates reliable pass/fail thresholds without labeled defects, and compiles the model for fast GPU inference with ONNX and NVIDIA TensorRT.

![MVTec AD Bottle Defect Heatmaps](assets/defect_heatmaps.png)

## How the pipeline works

The pipeline has three stages:

1. **Detecting defects from normal images (`models/dinomaly.py`, `models/patchcore.py`):** We compare two normal-only approaches on the same frozen `DINOv2` vision backbone (`vit_small_patch14_reg4_dinov2.lvd142m`, 392x392 input, 28x28 patch grid). `PatchCore` stores normal patch features in a memory bank and scores new images by nearest-neighbor distance. `Dinomaly` reconstructs normal patch features through a noisy bottleneck and an 8-block linear-attention decoder, flagging areas it fails to reconstruct. Training one unified `Dinomaly` model replaces 15 to 27 separate per-product models with almost no accuracy loss.
2. **Setting pass/fail thresholds (`conformal.py`):** A single unified model outputs different score scales for different products (a normal screw does not score like a normal circuit board). Using one global cutoff hurts recall. We hold out a clean calibration split of normal images (`D_fit` for training, `D_cal` for calibration, leaving `D_test` untouched) and compute a separate threshold per product (Mondrian split-conformal calibration). This keeps the false-alarm rate (FAR) near the target error budget `alpha` while raising defect recall by 4.8 to 10.7 points over a pooled cutoff.
3. **Deploying to GPU (`export.py`, `cli.py`):** We export the trained `Dinomaly` model to static ONNX (Opset 17) and compile strongly-typed TensorRT 11 engines (`bf16`, `fp16`, or `fp32`). An automated parity check verifies that the exported engine matches PyTorch FP32 outputs within `1e-2` before `defect-inspect` uses it.

## Benchmark results (NVIDIA A100-SXM4-40GB)

![Calibration and TensorRT Summary](assets/benchmark_summary.png)

Metrics below measure image-level detection (`Image AUROC`), pixel-level localization (`Pixel AUROC` and `AUPRO@0.30`), and best image-level F1 (`F1-max`). Raw JSON outputs live in `benchmarks/results/mvtec_15class_summary.json`, `benchmarks/results/visa_12class_summary.json`, and `benchmarks/results/cuda_tensorrt_benchmark.json`.

### 1. MVTec AD (15 classes, 5,354 images)

| Model | Mode | Backbone | Image AUROC | Pixel AUROC | AUPRO@0.30 | F1-max |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `PatchCore` (1% bank) | Per-class (15 banks) | `wide_resnet50_2` | 0.9777 | 0.9811 | 0.9200 | 0.9757 |
| `PatchCore` (1% bank) | Per-class (15 banks) | `dinov2_vits14_reg` | 0.9821 | 0.9743 | 0.9413 | 0.9760 |
| `PatchCore` (30k bank) | Unified (1 bank) | `dinov2_vits14_reg` | 0.9672 | 0.9759 | 0.9479 | 0.9585 |
| `Dinomaly` | Per-class (15 models) | `dinov2_vits14_reg` | **0.9926** | **0.9851** | **0.9542** | **0.9842** |
| `Dinomaly` (10k iters) | Unified (1 model) | `dinov2_vits14_reg` | 0.9895 | 0.9832 | 0.9521 | 0.9838 |

Unified `Dinomaly` drops only 0.31 points of Image AUROC compared to 15 separate per-class models, and beats unified `PatchCore` by 2.23 points on Image AUROC and 0.42 points on AUPRO@0.30.

### 2. VisA (12 multi-instance classes, 10,821 images, `split_csv/1cls.csv`)

| Model | Mode | Backbone | Image AUROC | Pixel AUROC | AUPRO@0.30 | F1-max |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `PatchCore` (1% bank) | Per-class (12 banks) | `dinov2_vits14_reg` | **0.9740** | 0.9793 | 0.9050 | 0.9368 |
| `PatchCore` (36k bank) | Unified (1 bank) | `dinov2_vits14_reg` | 0.9426 | 0.9837 | 0.9242 | 0.9014 |
| `Dinomaly` (10k iters) | Unified (1 model) | `dinov2_vits14_reg` | 0.9687 | **0.9879** | **0.9447** | **0.9384** |

Per-class `Dinomaly` ablations on `pcb1` and `macaroni2` (2k iters): `pcb1` reaches 0.9719 Image AUROC, 0.9979 Pixel AUROC, and 0.9764 AUPRO; `macaroni2` reaches 0.9142 Image AUROC, 0.9978 Pixel AUROC, and 0.9720 AUPRO.

**Where unified `Dinomaly` wins vs. struggles:**
- **Biggest gains over unified `PatchCore`:** Complex multi-part layouts where a fixed-size memory bank runs out of coverage. Unified `Dinomaly` improves Image AUROC on `pcb2` (`0.9814` vs `0.8550`, `+12.64` pts), `cable` (`0.9985` vs `0.8936`, `+10.49` pts), `pcb3` (`0.9772` vs `0.8852`, `+9.20` pts I-AUROC and `+8.15` pts AUPRO), and `pcb4` (`0.9915` vs `0.9340`, `+5.75` pts). It reaches `1.0000` Image AUROC on 8 of 15 MVTec classes.
- **Hardest categories:** Small parts with variable poses like `macaroni2` (`0.8764` I-AUROC vs `0.9163` unified `PatchCore`) and `screw` (`0.9201` I-AUROC) lose contrast in the image-level score, even though pixel localization stays high (`0.9554` and `0.9626` AUPRO). On `transistor`, unified `Dinomaly` wins Image AUROC (`0.9704` vs `0.9367`) but trails on AUPRO (`0.7636` vs `0.8133`) because reconstruction blurs large missing-component edges compared to exact patch k-NN.

### 3. Split-conformal calibration: Mondrian vs Pooled (unified `Dinomaly`)

| Dataset (split) | Target `alpha` | Mondrian FAR | Mondrian Recall | Pooled FAR | Pooled Recall | Recall gain (Mondrian vs Pooled) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.01 | 0.0104 | 0.5342 | 0.0073 | 0.5450 | -1.08 pts |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.05 | 0.0426 | **0.8108** | 0.0426 | 0.7358 | **+7.50 pts** |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.10 | 0.0998 | **0.9108** | 0.1008 | 0.8042 | **+10.66 pts** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.05 | 0.1071 | **0.9452** | 0.1071 | 0.8975 | **+4.77 pts** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.10 | 0.1799 | **0.9666** | 0.1820 | 0.9189 | **+4.77 pts** |

On VisA (i.i.d. `1cls.csv` split with 200 calibration images per class), the empirical false-alarm rate matches the target `alpha` closely (`0.0104`, `0.0426`, `0.0998`). Per-class Mondrian calibration adds 7.50 to 10.66 points of defect recall over a pooled cutoff. At `alpha=0.01`, Mondrian trails slightly (`-1.08` pts) because 200 calibration images only leave 2 tail samples per class.

On MVTec AD, empirical FAR sits above `alpha` (`0.1071` at `0.05`, `2.1x` target) because of minor camera and lighting shift between `train/good` and `test/good`. Even with that shift, Mondrian adds 4.77 points of recall at the same false-alarm rate.

To handle camera or lighting drift in production without labeled defects, conformal guards save their reference `cal_scores` distribution. Running `defect-inspect --check-shift` calls `detect_score_shift`, which runs a two-sample Kolmogorov-Smirnov test (`p < 0.01`) and checks whether empirical false alarms exceed `alpha`. When drift is flagged, `recalibrate_rolling_window` updates `tau` from a sliding window of verified normal images.

### 4. CUDA inference & TensorRT 11 deployment (unified `Dinomaly`, `392x392`)

The table below measures only the on-device GPU forward pass (`forward_anomaly_grid`). It excludes image decode, resize/normalize, host-device copies, and heatmap smoothing.

| Runtime (NVIDIA A100-SXM4-40GB) | Batch 1 p50 | Batch 1 img/s | Batch 8 p50 | Batch 8 img/s | Size | Parity vs PyTorch FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch Eager (`fp32`) | 14.29 ms | 70.0 | 44.80 ms | 178.6 | - | baseline |
| PyTorch Eager (`bf16`) | 20.57 ms | 48.6 | 21.67 ms | 369.2 | - | - |
| PyTorch `torch.compile` (`bf16`) | 6.08 ms | 164.5 | 10.29 ms | 777.7 | - | - |
| ONNX Opset 17 (`fp32`) | - | - | - | - | 128.53 MB | PASS (`grid_max_diff=1.4e-4`) |
| TensorRT 11 (`fp16`, 531/1977 FP32 layers) | 2.40 ms | 416.2 | 6.30 ms | 1,269.7 | 72.53 MB | **FAIL (`NaN`)** |
| **TensorRT 11 (`bf16`, 531/1977 FP32 layers)** | **1.99 ms** | **503.7** | **6.96 ms** | **1,150.1** | **73.05 MB** | **PASS (`grid_max_diff=0.0020`, `mse=2.5e-7`)** |

The parity gate caught an important failure mode in TensorRT `FP16`: DINOv2 register-token activations spike past FP16's `65,504` ceiling and overflow to `NaN`. Switching to strongly-typed `BF16` keeps FP32's exponent range and passes parity cleanly. It reaches 1.99 ms p50 at batch 1 (`7.18x` faster than Eager FP32 and `3.06x` faster than `torch.compile` BF16) and 1,150.1 img/s at batch 8 (`6.44x` over Eager).

In real deployment, CPU image processing can dominate kernel time. On a 900x900 MVTec `bottle` PNG measured locally on an Apple M4 Air (`benchmarks/results/mvtec_bottle_mps.json`), full end-to-end latency is `107.24 ms` p50 (`136.16 ms` p99): `16.42 ms` PNG decode (`cv2.imdecode`), `7.48 ms` resize/normalize, `79.95 ms` MPS forward pass, and `2.49 ms` upsample/Gaussian blur. Because CPU pre- and post-processing (`26.39 ms`) takes ~13x longer than the `1.99 ms` A100 TensorRT kernel, production L4, T4, or Jetson deployments should move decode and preprocessing onto the GPU (such as nvJPEG/DALI and GPU Gaussian blur). `export.benchmark_end_to_end_pipeline` is wired into `training/run_benchmarks.py` to log this full breakdown on future GPU runs.

## Setup and usage

Requires Python >= 3.11.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev,export]"
pytest -q
```

End-to-end CLI workflow (MVTec AD, VisA, or any `--normal-dir` folder):

```bash
defect-train --model dinomaly --dataset mvtec --data-root dataset/mvtec --categories bottle --cal-fraction 0.5 --iters 500 --out artifacts/bottle.pt
defect-calibrate --model-type dinomaly --checkpoint artifacts/bottle.pt --dataset mvtec --data-root dataset/mvtec --categories bottle --cal-fraction 0.5 --alpha 0.05 --out artifacts/bottle_conformal.json
defect-export --checkpoint artifacts/bottle.pt --precision bf16 --onnx-out artifacts/bottle_b1.onnx --engine-out artifacts/bottle_b1_bf16.engine
defect-bench --model-type dinomaly --checkpoint artifacts/bottle.pt --dataset mvtec --data-root dataset/mvtec --categories bottle --conformal artifacts/bottle_conformal.json
defect-inspect --backend tensorrt --checkpoint artifacts/bottle_b1_bf16.engine --input-dir path/to/images --conformal artifacts/bottle_conformal.json --check-shift --heatmap-dir artifacts/heatmaps
```

Use `--backend pytorch` (default) or `--backend onnx` in `defect-inspect` when running without TensorRT.

## Layout

```text
src/defect_detection/
  datasets.py        MVTec AD and VisA (split_csv/1cls.csv, mask > 0) loaders
  backbones.py       DINOv2-ViT-S/14-reg, WideResNet50-2, ResNet18 feature extractors
  conformal.py       pooled and Mondrian split-conformal calibration + guards
  export.py          ONNX Opset 17 export, TensorRT 10/11 builder, parity + latency harness
  metrics.py         Image-AUROC, Pixel-AUROC, AUPRO@0.30, F1-max
  cli.py             defect-train, defect-calibrate, defect-export, defect-bench, defect-inspect
  models/
    patchcore.py     PatchCore (coreset, stratified unified coreset, chunked k-NN, .npz I/O)
    dinomaly.py      Dinomaly (noisy bottleneck, FP32-safe LinearAttention2, StableAdamW, .pt I/O)
training/
  run_benchmarks.py       resumable 27-class MVTec AD + VisA + TensorRT benchmark runner
  colab_benchmarks.ipynb  Colab A100/L4 launcher
  README.md               Colab launch instructions
```
