# Industrial Visual Anomaly Detection

Manufacturing lines inspect dozens of product types where real defects are rare and unpredictable, so models must train on **normal images only**. This repo implements an end-to-end visual inspection pipeline in PyTorch (`PatchCore` baseline and unified `Dinomaly` on frozen `DINOv2-ViT-S/14-reg`), sets statistically controlled pass/fail thresholds via Mondrian split-conformal calibration, and exports to ONNX / NVIDIA TensorRT 11 (`BF16`) for `2 ms` GPU inference.

![MVTec AD Bottle Defect Heatmaps](assets/defect_heatmaps.png)

## How it works

1. **Unified multi-class anomaly detection (`models/dinomaly.py`, `models/patchcore.py`):** Compares `PatchCore` (CVPR 2022 memory bank + stratified coreset + chunked exact L2 k-NN) against `Dinomaly` (CVPR 2025 noisy bottleneck + 8-block FP32-safe `LinearAttention2` decoder + hard-mining cosine loss + `StableAdamW`) on the same frozen `timm` `vit_small_patch14_reg4_dinov2.lvd142m` backbone (`28x28` grid at `392x392`, blocks `[2..5]` and `[6..9]`, stripping CLS + 4 register tokens). One unified `Dinomaly` model replaces 15-27 per-product models with minimal accuracy drop.
2. **Leak-free pass/fail calibration (`conformal.py`):** Unifying multiple products into one model creates different anomaly score scales per product, so a single global cutoff hurts recall. Holding out a clean calibration split of normal images (`D_train = D_fit + D_cal`, keeping `D_test` untouched) and calibrating per product (Mondrian split-conformal) keeps false alarms near target `alpha` while adding `+4.8` to `+10.7` pts defect recall over a pooled threshold.
3. **ONNX / TensorRT 11 deployment with parity gating (`export.py`, `cli.py`):** Exports static ONNX Opset 17 (`dynamo=False`) and strongly-typed TensorRT 11 engines (`bf16`, `fp16`, or `fp32`), verifies output parity against PyTorch FP32 (`max_abs_error <= 1e-2`), and runs directly inside `defect-inspect --backend onnx|tensorrt`.

## Benchmark results (NVIDIA A100-SXM4-40GB)

![Calibration and TensorRT Summary](assets/benchmark_summary.png)

Raw JSON outputs live in `benchmarks/results/mvtec_15class_summary.json`, `benchmarks/results/visa_12class_summary.json`, and `benchmarks/results/cuda_tensorrt_benchmark.json`.

### 1. MVTec AD (15 classes, 5,354 images)

| Model | Mode | Backbone | Image AUROC | Pixel AUROC | AUPRO@0.30 | F1-max |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `PatchCore` (1% bank) | Per-class (15 banks) | `wide_resnet50_2` | 0.9777 | 0.9811 | 0.9200 | 0.9757 |
| `PatchCore` (1% bank) | Per-class (15 banks) | `dinov2_vits14_reg` | 0.9821 | 0.9743 | 0.9413 | 0.9760 |
| `PatchCore` (30k bank) | Unified (1 bank) | `dinov2_vits14_reg` | 0.9672 | 0.9759 | 0.9479 | 0.9585 |
| `Dinomaly` | Per-class (15 models) | `dinov2_vits14_reg` | **0.9926** | **0.9851** | **0.9542** | **0.9842** |
| `Dinomaly` (10k iters) | Unified (1 model) | `dinov2_vits14_reg` | 0.9895 | 0.9832 | 0.9521 | 0.9838 |

Unified `Dinomaly` drops only 0.31 pts Image AUROC from 15 separate models to 1 single model, beating unified `PatchCore` by +2.23 pts Image AUROC and +0.42 pts AUPRO@0.30.

### 2. VisA (12 multi-instance classes, 10,821 images, `split_csv/1cls.csv`)

| Model | Mode | Backbone | Image AUROC | Pixel AUROC | AUPRO@0.30 | F1-max |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `PatchCore` (1% bank) | Per-class (12 banks) | `dinov2_vits14_reg` | **0.9740** | 0.9793 | 0.9050 | 0.9368 |
| `PatchCore` (36k bank) | Unified (1 bank) | `dinov2_vits14_reg` | 0.9426 | 0.9837 | 0.9242 | 0.9014 |
| `Dinomaly` (10k iters) | Unified (1 model) | `dinov2_vits14_reg` | 0.9687 | **0.9879** | **0.9447** | **0.9384** |

Per-class `Dinomaly` ablations on `pcb1` and `macaroni2` (2k iters): `pcb1` hits 0.9719 Image / 0.9979 Pixel / 0.9764 AUPRO; `macaroni2` hits 0.9142 Image / 0.9978 Pixel / 0.9720 AUPRO.

**Slice-based error analysis (where unified `Dinomaly` wins vs. struggles):**
- **Biggest gains over unified `PatchCore`:** Complex multi-component layouts where a fixed memory bank loses coverage: `pcb2` (`0.9814` vs `0.8550`, `+12.64` pts), `cable` (`0.9985` vs `0.8936`, `+10.49` pts), `pcb3` (`0.9772` vs `0.8852`, `+9.20` pts I-AUROC and `+8.15` pts AUPRO), and `pcb4` (`0.9915` vs `0.9340`, `+5.75` pts). Unified `Dinomaly` reaches `1.0000` Image AUROC on 8 of 15 MVTec classes.
- **Hardest slices & failure modes:** Small, pose-variant parts like `macaroni2` (`0.8764` I-AUROC vs `0.9163` unified `PatchCore`) and `screw` (`0.9201` I-AUROC) suffer image-level score dilution even though pixel localization stays high (`0.9554` and `0.9626` AUPRO). On `transistor`, unified `Dinomaly` wins Image AUROC (`0.9704` vs `0.9367`) but trails on AUPRO (`0.7636` vs `0.8133`) because reconstruction softens large missing-component boundaries compared to exact patch k-NN.

### 3. Split-conformal calibration: Mondrian vs Pooled (unified `Dinomaly`)

| Dataset (split) | Target `alpha` | Mondrian FAR | Mondrian Recall | Pooled FAR | Pooled Recall | Recall gain (Mondrian vs Pooled) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.01 | 0.0104 | 0.5342 | 0.0073 | 0.5450 | -1.08 pts |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.05 | 0.0426 | **0.8108** | 0.0426 | 0.7358 | **+7.50 pts** |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.10 | 0.0998 | **0.9108** | 0.1008 | 0.8042 | **+10.66 pts** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.05 | 0.1071 | **0.9452** | 0.1071 | 0.8975 | **+4.77 pts** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.10 | 0.1799 | **0.9666** | 0.1820 | 0.9189 | **+4.77 pts** |

On VisA (i.i.d. `1cls.csv` split, `n_cal=200`/class), empirical normal FAR tracks target `alpha` tightly (`0.0104`, `0.0426`, `0.0998`), and Mondrian per-class calibration gains +7.50 to +10.66 pts defect recall over a pooled threshold (while trailing slightly at `alpha=0.01`, `-1.08` pts, where `n_cal=200` gives only 2 tail samples per class). On MVTec AD, empirical FAR sits above nominal `alpha` (`0.1071` at `0.05`, `2.1x` target) due to minor capture shift between `train/good` and `test/good`, while Mondrian still adds +4.77 pts recall at identical FAR.

- **Handling exchangeability shift without labeled defects (`conformal.py`):** Conformal guards persist their reference calibration score distribution (`cal_scores`). In production, `detect_score_shift` (exposed via `defect-inspect --check-shift`) runs a two-sample Kolmogorov-Smirnov test (`p < 0.01`) and monitors empirical exceedance rate against `alpha` to flag lighting/camera/batch drift. Once drift is flagged, `recalibrate_rolling_window` refits `tau` on a fresh sliding window of verified-normal line images without requiring labeled defects.

### 4. CUDA inference & TensorRT 11 deployment (unified `Dinomaly`, `392x392`)

Table below reports **on-device GPU forward pass** (`forward_anomaly_grid`, excluding image decode, resize/normalize, H2D/D2H, and heatmap smoothing):

| Runtime (NVIDIA A100-SXM4-40GB) | Batch 1 p50 | Batch 1 img/s | Batch 8 p50 | Batch 8 img/s | Size | Parity vs PyTorch FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch Eager (`fp32`) | 14.29 ms | 70.0 | 44.80 ms | 178.6 | - | baseline |
| PyTorch Eager (`bf16`) | 20.57 ms | 48.6 | 21.67 ms | 369.2 | - | - |
| PyTorch `torch.compile` (`bf16`) | 6.08 ms | 164.5 | 10.29 ms | 777.7 | - | - |
| ONNX Opset 17 (`fp32`) | - | - | - | - | 128.53 MB | PASS (`grid_max_diff=1.4e-4`) |
| TensorRT 11 (`fp16`, 531/1977 FP32 layers) | 2.40 ms | 416.2 | 6.30 ms | 1,269.7 | 72.53 MB | **FAIL (`NaN`)** |
| **TensorRT 11 (`bf16`, 531/1977 FP32 layers)** | **1.99 ms** | **503.7** | **6.96 ms** | **1,150.1** | **73.05 MB** | **PASS (`grid_max_diff=0.0020`, `mse=2.5e-7`)** |

- **Negative result caught by the parity gate:** Strongly-typed TensorRT 11 `FP16` overflows to `NaN` because DINOv2 register-token activations spike past FP16's `65,504` ceiling. Switching the strongly-typed ONNX export to `BF16` (preserving FP32's 8-bit exponent range) passes parity cleanly at **1.99 ms p50 (503.7 img/s, 7.18x over Eager FP32 and 3.06x over `torch.compile` BF16)** at `b=1` and **1,150.1 img/s (6.44x over Eager)** at `b=8`.
- **End-to-end host overhead vs. GPU forward pass:** On a real `900x900` MVTec `bottle` PNG measured locally on Apple M4 Air (`benchmarks/results/mvtec_bottle_mps.json`), full end-to-end latency is `107.24 ms` p50 / `136.16 ms` p99 (`9.3 img/s`): `16.42 ms` PNG decode (`cv2.imdecode`) + `7.48 ms` resize/normalize + `79.95 ms` MPS forward + `2.49 ms` upsample/Gaussian blur. Because CPU decode/pre/post (`26.39 ms`) is ~13x slower than the `1.99 ms` A100 TensorRT forward pass, production L4/T4/Jetson deployments need GPU-side decode and preprocessing (e.g., nvJPEG/DALI + GPU Gaussian blur) to realize the kernel speedup. `export.benchmark_end_to_end_pipeline` is wired into `training/run_benchmarks.py` to log full stage breakdowns on future L4/T4/A100 runs.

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
