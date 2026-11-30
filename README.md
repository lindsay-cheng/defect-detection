# Industrial Visual Anomaly Detection

PyTorch visual anomaly detection library (`PatchCore` and `Dinomaly`) with split-conformal risk control and ONNX / NVIDIA TensorRT deployment, benchmarked across 27 industrial products (MVTec AD + VisA).

## Architecture

- **Shared representation:** Frozen `timm` `vit_small_patch14_reg4_dinov2.lvd142m` (`28x28` patch grid at `392x392`, intermediate blocks `[2..5]` and `[6..9]`, stripping CLS + 4 register tokens), plus `wide_resnet50_2` and `resnet18` CNN baselines.
- **PatchCore (Roth et al., CVPR 2022):** Zero-training memory bank with Johnson-Lindenstrauss projection, greedy minimax coreset subsampling, class-balanced 2-stage stratified coreset (per-class coreset merged into one unified bank), and 2D-chunked exact L2 k-NN.
- **Dinomaly (Guo et al., CVPR 2025):** Trained noisy bottleneck MLP (`drop=0.2`), 8 `LinearAttention2` decoder blocks (FP32-upcast `LayerNorm` and attention reductions), hard-mining cosine loss (`p_final=0.9`), vendored sync-free `StableAdamW`, and frozen-encoder feature caching.
- **Dual-protocol split-conformal calibration:**
  - *Protocol A (paper parity):* Full `D_train` for Image-AUROC, Pixel-AUROC, AUPRO@0.30, and F1-max.
  - *Protocol B (leak-free calibration):* Disjoint split of `D_train = D_fit + D_cal` (keeping `D_test` untouched): `50/50` on MVTec AD and `n_cal = 200` per class on VisA, comparing **Mondrian (per-class)** vs **Pooled** conformal guards.
- **Deployment:** Static-shape ONNX Opset 17 export (`dynamo=False`) and strongly-typed NVIDIA TensorRT 11 engine compilation (`BF16`/`FP16` mixed precision with FP32-protected `LayerNorm`, `LinearAttention2` reductions, and cosine norms), gated on `max_abs_error <= 1e-2` vs PyTorch FP32.

## Benchmark results (NVIDIA A100-SXM4-40GB)

Raw JSON outputs live in `benchmarks/results/mvtec_15class_summary.json`, `benchmarks/results/visa_12class_summary.json`, and `benchmarks/results/cuda_tensorrt_benchmark.json`.

### 1. MVTec AD (15 classes, 5,354 images, 2x2 controlled matrix)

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

### 3. Split-conformal calibration: Mondrian vs Pooled (unified `Dinomaly`)

| Dataset (split) | Target `alpha` | Mondrian FAR | Mondrian Recall | Pooled FAR | Pooled Recall | Recall gain (Mondrian vs Pooled) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.01 | 0.0104 | 0.5342 | 0.0073 | 0.5450 | -1.08 pts |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.05 | 0.0426 | **0.8108** | 0.0426 | 0.7358 | **+7.50 pts** |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.10 | 0.0998 | **0.9108** | 0.1008 | 0.8042 | **+10.66 pts** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.05 | 0.1071 | **0.9452** | 0.1071 | 0.8975 | **+4.77 pts** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.10 | 0.1799 | **0.9666** | 0.1820 | 0.9189 | **+4.77 pts** |

On VisA (i.i.d. `1cls.csv` split, `n_cal=200`/class), empirical normal FAR tracks target `alpha` tightly (`0.0104`, `0.0426`, `0.0998`), and Mondrian per-class calibration gains +7.50 to +10.66 pts defect recall over a pooled threshold because unified anomaly score scales vary across product categories. On MVTec AD, empirical FAR sits above nominal `alpha` due to minor capture shift between `train/good` and `test/good`, while Mondrian still adds +4.77 pts recall at identical FAR.

### 4. CUDA inference & TensorRT 11 deployment (unified `Dinomaly`, `392x392`)

| Runtime (NVIDIA A100-SXM4-40GB) | Batch 1 p50 | Batch 1 img/s | Batch 8 p50 | Batch 8 img/s | Size | Parity vs PyTorch FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch Eager (`fp32`) | 14.29 ms | 70.0 | 44.80 ms | 178.6 | - | baseline |
| PyTorch Eager (`bf16`) | 20.57 ms | 48.6 | 21.67 ms | 369.2 | - | - |
| PyTorch `torch.compile` (`bf16`) | 6.08 ms | 164.5 | 10.29 ms | 777.7 | - | - |
| ONNX Opset 17 (`fp32`) | - | - | - | - | 128.53 MB | PASS (`grid_max_diff=1.4e-4`) |
| TensorRT 11 (`fp16`, 531/1977 FP32 layers) | 2.40 ms | 416.2 | 6.30 ms | 1,269.7 | 72.53 MB | **FAIL (`NaN`)** |
| **TensorRT 11 (`bf16`, 531/1977 FP32 layers)** | **1.99 ms** | **503.7** | **6.96 ms** | **1,150.1** | **73.05 MB** | **PASS (`grid_max_diff=0.0020`, `mse=2.5e-7`)** |

- **Negative result caught by the parity gate:** Strongly-typed TensorRT 11 `FP16` overflows to `NaN` because DINOv2 register-token activations spike past FP16's `65,504` ceiling. Switching the strongly-typed ONNX export to `BF16` (preserving FP32's 8-bit exponent range) passes parity cleanly at **1.99 ms p50 (503.7 img/s, 7.18x over Eager FP32 and 3.06x over `torch.compile` BF16)** at `b=1` and **1,150.1 img/s (6.44x over Eager)** at `b=8`.
- Local Apple M4 Air MPS reference (`benchmarks/results/v3_mvtec_bottle_local.json`): `111.17 ms` p50 (`9.0 img/s`) at `b=1`.

## Layout

```text
src/defect_detection/
  config.py          EngineConfig dataclass + YAML loader
  logging.py         logging setup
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
  run_colab_v3.py    resumable 27-class MVTec AD + VisA + TensorRT benchmark runner
  colab_v3.ipynb     Colab A100/L4 launcher
  README.md          Colab launch instructions
```

## Setup and usage

Requires Python >= 3.11.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev,export]"
pytest -q
```

CLI examples (MVTec AD, VisA, or any custom `--normal-dir` folder):

```bash
defect-train --model dinomaly --dataset mvtec --data-root dataset/mvtec --categories bottle --iters 500 --out artifacts/bottle.pt
defect-calibrate --model-type dinomaly --checkpoint artifacts/bottle.pt --dataset mvtec --data-root dataset/mvtec --categories bottle --cal-fraction 0.5 --alpha 0.05 --out artifacts/bottle_conformal.json
defect-export --checkpoint artifacts/bottle.pt --onnx-out artifacts/bottle_b1.onnx --engine-out artifacts/bottle_b1_bf16.engine
defect-bench --model-type dinomaly --checkpoint artifacts/bottle.pt --dataset mvtec --data-root dataset/mvtec --categories bottle --conformal artifacts/bottle_conformal.json
defect-inspect --model-type dinomaly --checkpoint artifacts/bottle.pt --input-dir path/to/images --conformal artifacts/bottle_conformal.json --heatmap-dir artifacts/heatmaps
```

## Prior versions

- `v2-bottle-conveyor`: earlier real-time YOLO11s + ByteTrack + CoreML bottle conveyor app.
