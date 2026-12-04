# Industrial visual anomaly detection

A normal-only visual inspection pipeline for high-mix, fixed-camera lines where defect labels are unavailable or incomplete. It implements [Dinomaly](https://arxiv.org/abs/2405.14325) (CVPR 2025) from scratch in PyTorch on frozen `DINOv2` features, adds label-free per-SKU threshold calibration, and exports verified TensorRT 11 `BF16` engines:

- **One model across 27 product types:** reaches `0.9895` Image AUROC on MVTec AD (15 classes) and `0.9687` on VisA (12 classes) trained on defect-free images only.
- **Label-free per-SKU pass/fail thresholds:** Mondrian split-conformal calibration adds `+7.50` to `+10.66` percentage points of defect recall over a global cutoff on VisA (`0.8108` recall at `0.0426` false-alarm rate for `alpha=0.05`).
- **Verified TensorRT 11 `BF16` inference:** runs in `1.99 ms` p50 at batch 1 on an NVIDIA A100 (`7.18x` faster than PyTorch Eager FP32 and `3.06x` faster than `torch.compile`), after an automated FP32 parity check caught `NaN` outputs in TensorRT `FP16`.

Pipeline stages: `defect-train` fits the model on normal images, `defect-calibrate` sets per-SKU cutoffs (`tau`) from a held-out normal split, `defect-export` compiles ONNX and TensorRT `BF16` behind a numerical parity check, and `defect-inspect` scores new frames and writes defect heatmaps.

![MVTec AD Bottle Defect Heatmaps](assets/defect_heatmaps.png)
*MVTec AD `bottle` test images run through `Dinomaly` with split-conformal calibration (`alpha=0.05`, a 5% target false-alarm rate, threshold `tau=0.142`). Columns show the raw input, ground-truth defect mask, anomaly heatmap, and final overlay with its pass/reject verdict.*

## How it works

`Dinomaly` reads 392x392 images through a frozen `dinov2_vits14_reg` backbone (a 28x28 patch grid). It passes those patch features through a noisy bottleneck (dropout prevents a trivial identity copy) and an 8-block linear-attention decoder, then flags regions the decoder fails to reconstruct. Linear attention avoids sharp softmax copying, letting one network cover all 15 MVTec AD categories within 0.31 percentage points of Image AUROC compared with 15 separate per-class models.

A normal screw and a normal circuit board have different anomaly score scales inside one model, so a single global cutoff is too loose for one product and too tight for another. To set cutoffs without defect labels, `conformal.py` splits normal data into `D_fit` for training and `D_cal` for calibration while keeping `D_test` untouched. It then computes a separate threshold `tau` per product using Mondrian (per-class) split-conformal calibration.

For deployment, `export.py` traces a mixed-precision static ONNX graph (Opset 17) and compiles TensorRT 11 engines (`bf16`, `fp16`, or `fp32`). `defect-export` checks the exported engine against PyTorch FP32 (`max_abs_error <= 1e-2`) and exits non-zero if parity fails.

## Benchmark results (NVIDIA A100-SXM4-40GB)

Evaluated on MVTec AD and VisA as stand-in multi-SKU datasets. Metrics report image-level detection (`Image AUROC`), pixel-level localization (`Pixel AUROC` and `AUPRO@0.30`, per-region overlap up to 0.30 false-positive rate), and best image-level F1 (`F1-max`). Full JSON logs are in `benchmarks/results/`.

### 1. Detection and localization (`dinov2_vits14_reg`, 392x392)

| Dataset | Mode | Image AUROC | Pixel AUROC | AUPRO@0.30 | F1-max |
| --- | --- | ---: | ---: | ---: | ---: |
| MVTec AD (15 classes, 5,354 images) | Per-class (15 models) | **0.9926** | **0.9851** | **0.9542** | **0.9842** |
| MVTec AD (15 classes, 5,354 images) | Unified (1 model, 10k iters) | 0.9895 | 0.9832 | 0.9521 | 0.9838 |
| VisA (12 classes, 10,821 images) | Unified (1 model, 10k iters) | 0.9687 | 0.9879 | 0.9447 | 0.9384 |

Collapsing 15 separate MVTec AD models into one costs 0.31 percentage points of Image AUROC, and unified `Dinomaly` reaches `1.0000` Image AUROC on 8 of 15 MVTec categories. On VisA, multi-part boards exceed `0.97` Image AUROC (`pcb2` `0.9814`, `pcb3` `0.9772`, `pcb4` `0.9915`).

Accuracy drops on two part types. Small parts that rotate freely, like `macaroni2` (`0.8764`) and `screw` (`0.9201`), lose signal in the image-level score even when pixel localization stays above `0.95` AUPRO@0.30. On `transistor`, reconstruction softens the edges of large missing components (`0.7636` AUPRO@0.30) even though Image AUROC stays at `0.9704`.

### 2. Split-conformal calibration: Mondrian vs pooled (unified `Dinomaly`)

`FAR` is the empirical false-alarm rate on normal test images.

| Dataset (split) | Target `alpha` | Mondrian FAR | Mondrian Recall | Pooled FAR | Pooled Recall | Recall gain (Mondrian vs Pooled) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.01 | 0.0104 | 0.5342 | 0.0073 | 0.5450 | -1.08 pp |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.05 | 0.0426 | **0.8108** | 0.0426 | 0.7358 | **+7.50 pp** |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.10 | 0.0998 | **0.9108** | 0.1008 | 0.8042 | **+10.66 pp** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.05 | 0.1071 | **0.9452** | 0.1071 | 0.8975 | **+4.77 pp** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.10 | 0.1799 | **0.9666** | 0.1820 | 0.9189 | **+4.77 pp** |

On VisA's standard i.i.d. split (`200` calibration images per class), the empirical FAR tracks `alpha` (`0.0104`, `0.0426`, `0.0998`), and per-class thresholds add 7.50 to 10.66 percentage points of recall over a pooled cutoff at `alpha >= 0.05`. At `alpha=0.01`, Mondrian loses 1.08 percentage points because 200 images leave only 2 tail samples per class to estimate the 99th percentile.

MVTec AD misses the target: empirical FAR reaches `0.1071` at `alpha=0.05` (2.1x target), though Mondrian still adds 4.77 percentage points of recall at the same FAR. Calibration images come from `train/good` and evaluation normals from `test/good`, and we have not yet isolated capture shift from `D_fit`/`D_cal` near-duplicate overlap.

### 3. CUDA inference and TensorRT 11 deployment (unified `Dinomaly`, 392x392)

Timings below measure the on-device GPU forward pass only, excluding image decode, resize/normalize, host-device copies, and heatmap smoothing.

| Runtime (NVIDIA A100-SXM4-40GB) | Batch 1 p50 | Batch 1 img/s | Batch 8 p50 | Batch 8 img/s | Size (b=1) | Parity vs PyTorch FP32 (b=1) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch Eager (`fp32`) | 14.29 ms | 70.0 | 44.80 ms | 178.6 | - | baseline |
| PyTorch Eager (`bf16`) | 20.57 ms | 48.6 | 21.67 ms | 369.2 | - | - |
| PyTorch `torch.compile` (`bf16`) | 6.08 ms | 164.5 | 10.29 ms | 777.7 | - | - |
| ONNX Opset 17 (`fp32`) | - | - | - | - | 128.53 MB | PASS (`max_abs_diff=1.4e-4`) |
| TensorRT 11 (`fp16`, 531/1977 forced FP32) | 2.40 ms | 416.2 | 6.30 ms | 1,269.7 | 72.53 MB | **FAIL (`NaN`)** |
| **TensorRT 11 (`bf16`, 531/1977 FP32 ONNX ops)** | **1.99 ms** | **503.7** | **6.96 ms** | **1,150.1** | **73.05 MB** | **PASS (`max_abs_diff=0.0020`, `mse=2.5e-7`)** |

TensorRT `FP16` runs in 2.40 ms, but fails parity with `NaN` outputs even with 531 of 1,977 layers forced to FP32. Overflow above FP16's `65,504` limit is likely, though we did not profile activation magnitudes. Switching to `BF16` via `torch.amp.autocast` ONNX export (which leaves 531 of 1,977 ops in FP32) and `BuilderFlag.BF16` keeps FP32's exponent range and passes parity (`max_abs_diff=0.0020`). It finishes in 1.99 ms p50 at batch 1 (`7.18x` faster than Eager FP32 and `3.06x` faster than `torch.compile`) and 1,150.1 img/s at batch 8 (`6.44x` over Eager).

![Calibration and TensorRT Summary](assets/benchmark_summary.png)
*Summary of Sections 2 and 3. Left: defect recall for per-class (Mondrian) vs global (pooled) conformal thresholds. Middle: empirical normal FAR against target `alpha` on VisA (green) and MVTec AD (orange). Right: batch-1 A100 forward-pass latency across runtimes, including the TensorRT FP16 `NaN` failure.*

## Scope and tradeoffs

- **Standalone implementation.** Built from scratch instead of wrapping `anomalib` to control the `Dinomaly` modules and the TensorRT 11 `BF16` export and parity path directly.
- **When unified beats per-SKU.** On a single-product batch line, isolated per-SKU models are safer and swap in milliseconds. A unified model with per-SKU `tau` values only pays off on high-mix lines or multi-camera edge boxes where keeping dozens of TensorRT engines in VRAM is the bottleneck. That setup also requires SKU metadata from a PLC (factory controller) or barcode scanner; without a SKU ID, Mondrian falls back to the pooled cutoff.
- **Calibration limits.** Beating a pooled cutoff shows that unified anomaly scores are uncalibrated across classes. Against a naive per-class percentile at `n=200` (`alpha=0.05`), split-conformal shifts the cutoff by one rank (`191` vs `190`) to add a finite-sample coverage guarantee and a feasibility guard (`n >= 19` for `alpha=0.05`). The saved benchmark JSONs record aggregate FAR and omit worst-case per-class FAR.
- **Edge deployment gaps.** Native `BF16` requires Ampere or newer GPUs (`A100`, `L4`, `Jetson Orin`; Turing `T4` lacks hardware `BF16` Tensor Cores). End-to-end p95/p99 latency will exceed the `1.99 ms` A100 forward pass because CPU image decode and preprocessing dominate unless you move them to the GPU (nvJPEG/DALI). Resizing 2,000-5,000 px camera frames to `392x392` (`28x28` patches) will also miss sub-millimeter defects without tiled or two-stage inference.

## Setup and usage

Requires Python >= 3.11.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev,export]"
pytest -q
```

Install `tensorrt` separately on a CUDA host (for example `pip install tensorrt-cu12`) to build or run `.engine` files. Without TensorRT, use `--backend pytorch` or `--backend onnx` in `defect-inspect`.

Download MVTec AD or VisA into `dataset/` (or pass `--normal-dir path/to/normal_images` to train on your own folder). `split_normal_calibration` uses a fixed seed (`42`), so passing the same `--cal-fraction` to `defect-train` and `defect-calibrate` keeps the training and calibration splits disjoint:

```bash
# 1. Train unified or per-class model (pass multiple names to --categories for multi-SKU)
defect-train --dataset mvtec --data-root dataset/mvtec --categories bottle --cal-fraction 0.5 --iters 500 --out artifacts/bottle.pt

# 2. Calibrate split-conformal pass/fail threshold (add --mondrian for per-SKU thresholds)
defect-calibrate --checkpoint artifacts/bottle.pt --dataset mvtec --data-root dataset/mvtec --categories bottle --cal-fraction 0.5 --alpha 0.05 --out artifacts/bottle_conformal.json

# 3. Export to ONNX + TensorRT 11 BF16 with parity check
defect-export --checkpoint artifacts/bottle.pt --precision bf16 --onnx-out artifacts/bottle_b1.onnx --engine-out artifacts/bottle_b1_bf16.engine

# 4. Inspect images and save defect heatmaps (pass --category <sku> for Mondrian cutoffs)
defect-inspect --backend tensorrt --checkpoint artifacts/bottle_b1_bf16.engine --input-dir path/to/images --conformal artifacts/bottle_conformal.json --category bottle --heatmap-dir artifacts/heatmaps

# Optional: evaluate AUROC, AUPRO, and conformal metrics on a labeled test split
defect-bench --checkpoint artifacts/bottle.pt --dataset mvtec --data-root dataset/mvtec --categories bottle --conformal artifacts/bottle_conformal.json
```

## Layout

```text
src/defect_detection/
  datasets.py        MVTec AD, VisA, and custom-folder image/mask loaders
  backbones.py       frozen dinov2_vits14_reg multiscale feature extractor
  conformal.py       pooled and Mondrian split-conformal calibration
  export.py          ONNX Opset 17 export, TensorRT 11 builder, parity checks, latency benchmark
  metrics.py         Image AUROC, Pixel AUROC, AUPRO@0.30, F1-max
  cli.py             defect-train, defect-calibrate, defect-export, defect-bench, defect-inspect
  models/
    dinomaly.py      Dinomaly encoder-decoder, hard-mining cosine loss, StableAdamW, checkpoint I/O
training/
  run_benchmarks.py       resumable 27-class MVTec AD + VisA + TensorRT benchmark runner
  colab_benchmarks.ipynb  Colab A100/L4 launcher
  README.md               Colab launch instructions
```
