# Industrial visual anomaly detection

On a factory line that builds dozens of different parts under a fixed camera, collecting photos of good parts is easy. Collecting examples of every defect is much harder, because defects are rare and new failure modes show up without warning. The goal of this project is to build a visual inspection system that learns only from defect-free photos, decides pass or fail for each product without ever seeing a labeled defect, and compiles down to fast TensorRT inference without silent precision bugs.

This repository is a standalone PyTorch implementation of [Dinomaly](https://arxiv.org/abs/2405.14325) (CVPR 2025) paired with per-product threshold calibration and TensorRT 11 `BF16` export. Because real factory imagery is proprietary, it is evaluated on MVTec AD (15 object types) and VisA (12 object types) as stand-in multi-product datasets. Across those 27 categories, one shared model reaches `0.9895` Image AUROC on MVTec AD and `0.9687` on VisA, per-product thresholds add `7.5` to `10.7` percentage points of recall on VisA over a global cutoff, and TensorRT `BF16` brings batch-1 inference on an NVIDIA A100 down to `1.99 ms` (`7.18x` faster than eager PyTorch and `3.06x` faster than `torch.compile`).

![MVTec AD Bottle Defect Heatmaps](assets/defect_heatmaps.png)
*MVTec AD `bottle` test images run through `Dinomaly` with per-product calibration (`alpha=0.05`, threshold `tau=0.142`). From left to right: input photo, ground-truth defect mask, anomaly heatmap, and final overlay with the pass or reject decision.*

## How it works

The pipeline has four steps: `defect-train` fits one model on defect-free images, `defect-calibrate` sets a pass/fail cutoff per product from a held-out normal split, `defect-export` compiles the model to ONNX and TensorRT `BF16` behind a numerical check, and `defect-inspect` scores new frames and saves defect heatmaps.

### Learning normal without defect labels

Each 392x392 image passes through a frozen `DINOv2` vision backbone (`dinov2_vits14_reg`), which turns the photo into a 28x28 grid of patch features. `Dinomaly` feeds those features through a noisy bottleneck with dropout and an 8-block linear-attention decoder whose job is to reconstruct the original patches. Dropout and linear attention keep the decoder from learning a trivial copy shortcut, so it reconstructs normal surfaces cleanly and fails on scratches, dents, or missing components. The reconstruction error at each patch forms the defect heatmap, and the mean of the highest-error patches gives the image score. Because one decoder can hold many object types at once, a single model covers all 15 MVTec AD categories within `0.31` percentage points of Image AUROC compared with training 15 separate models.

### Turning a score into a pass or fail decision

A raw anomaly score like `0.14` means little on its own, and normal screws sit on a different score scale than normal circuit boards inside the same model. A single global threshold is too loose for one product and too tight for another. To set usable cutoffs without defect labels, `conformal.py` holds out a clean slice of normal photos (`D_cal`) that the model never saw during training (`D_fit`), scores them, and picks a separate cutoff (`tau`) for each product at the quantile matching a target false-alarm rate (`alpha`). In statistics, this is Mondrian (per-class) split-conformal calibration.

### Compiling to TensorRT without silent precision bugs

Exporting a Vision Transformer to TensorRT `FP16` is fast and easy to break silently. On an A100, our `FP16` engine ran in `2.40 ms` while outputting `NaN`, even after forcing 531 of 1,977 layers to `FP32`. Because `defect-export` compares every exported engine against PyTorch `FP32` (`max_abs_error <= 0.01`) and exits non-zero on failure, it caught the `NaN` immediately. Switching to `BF16` through `torch.amp.autocast` ONNX export and TensorRT's `BF16` builder keeps `FP32`'s wide exponent range, passes parity within `0.0020` max absolute error, and runs in `1.99 ms` at batch 1.

## Benchmark results

All runs below were measured on an NVIDIA A100-SXM4-40GB using MVTec AD and VisA as stand-in multi-product datasets. The tables report image-level detection (`Image AUROC`), pixel-level localization (`Pixel AUROC` and `AUPRO@0.30`, which measures region overlap up to a 30% false-positive rate), and best image-level F1 (`F1-max`). Full JSON logs live in `benchmarks/results/`.

### Detection and localization (`dinov2_vits14_reg`, 392x392)

| Dataset | Mode | Image AUROC | Pixel AUROC | AUPRO@0.30 | F1-max |
| --- | --- | ---: | ---: | ---: | ---: |
| MVTec AD (15 classes, 5,354 images) | Per-class (15 models) | **0.9926** | **0.9851** | **0.9542** | **0.9842** |
| MVTec AD (15 classes, 5,354 images) | Unified (1 model, 10k iters) | 0.9895 | 0.9832 | 0.9521 | 0.9838 |
| VisA (12 classes, 10,821 images) | Unified (1 model, 10k iters) | 0.9687 | 0.9879 | 0.9447 | 0.9384 |

Collapsing 15 MVTec AD models into one costs `0.31` percentage points of Image AUROC, and the unified model reaches `1.0000` Image AUROC on 8 of the 15 categories. On VisA, complex multi-part circuit boards all exceed `0.97` Image AUROC (`pcb2` at `0.9814`, `pcb3` at `0.9772`, `pcb4` at `0.9915`).

Accuracy drops on two types of parts. Small objects that rotate freely, such as `macaroni2` (`0.8764`) and `screw` (`0.9201`), lose signal in the image-level score even while pixel localization stays above `0.95` AUPRO@0.30. On `transistor`, reconstruction blurs the boundary of large missing components (`0.7636` AUPRO@0.30) even though Image AUROC stays at `0.9704`.

### Per-product vs global calibration (unified `Dinomaly`)

`FAR` below is the empirical false-alarm rate on normal test images.

| Dataset (split) | Target `alpha` | Mondrian FAR | Mondrian Recall | Pooled FAR | Pooled Recall | Recall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.01 | 0.0104 | 0.5342 | 0.0073 | 0.5450 | -1.08 pp |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.05 | 0.0426 | **0.8108** | 0.0426 | 0.7358 | **+7.50 pp** |
| VisA (`n_fit=6,259`, `n_cal=2,400`, `200`/class) | 0.10 | 0.0998 | **0.9108** | 0.1008 | 0.8042 | **+10.66 pp** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.05 | 0.1071 | **0.9452** | 0.1071 | 0.8975 | **+4.77 pp** |
| MVTec AD (`n_fit=1,814`, `n_cal=1,815`, `50/50`) | 0.10 | 0.1799 | **0.9666** | 0.1820 | 0.9189 | **+4.77 pp** |

On VisA's standard i.i.d. split (`200` calibration images per class), empirical FAR tracks `alpha` closely (`0.0104`, `0.0426`, `0.0998`), and per-product thresholds add `7.50` to `10.66` percentage points of recall over a pooled threshold at `alpha >= 0.05`. At `alpha=0.01`, per-product calibration loses `1.08` percentage points because 200 images leave only 2 tail samples per class to estimate the 99th percentile.

MVTec AD does not hold the target false-alarm rate. Empirical FAR reaches `0.1071` at `alpha=0.05` (`2.1x` the target), though per-product thresholds still add `4.77` percentage points of recall at that same FAR. Because calibration images come from `train/good` and test normals come from `test/good`, a capture shift between those splits likely breaks the i.i.d. assumption.

### CUDA inference and TensorRT 11 deployment (unified `Dinomaly`, 392x392)

Timings measure the on-device GPU forward pass only, excluding image decoding, resizing, host-device copies, and heatmap smoothing.

| Runtime (NVIDIA A100-SXM4-40GB) | Batch 1 p50 | Batch 1 img/s | Batch 8 p50 | Batch 8 img/s | Size (b=1) | Parity vs PyTorch FP32 (b=1) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch Eager (`fp32`) | 14.29 ms | 70.0 | 44.80 ms | 178.6 | - | baseline |
| PyTorch Eager (`bf16`) | 20.57 ms | 48.6 | 21.67 ms | 369.2 | - | - |
| PyTorch `torch.compile` (`bf16`) | 6.08 ms | 164.5 | 10.29 ms | 777.7 | - | - |
| ONNX Opset 17 (`fp32`) | - | - | - | - | 128.53 MB | PASS (`max_abs_diff=1.4e-4`) |
| TensorRT 11 (`fp16`, 531/1977 forced FP32) | 2.40 ms | 416.2 | 6.30 ms | 1,269.7 | 72.53 MB | **FAIL (`NaN`)** |
| **TensorRT 11 (`bf16`, 531/1977 FP32 ONNX ops)** | **1.99 ms** | **503.7** | **6.96 ms** | **1,150.1** | **73.05 MB** | **PASS (`max_abs_diff=0.0020`, `mse=2.5e-7`)** |

Overflow above `FP16`'s `65,504` ceiling is the likely cause of the `FP16` `NaN` failure, though we did not profile per-layer activation magnitudes. Switching to `BF16` via `torch.amp.autocast` ONNX export (which keeps 531 of 1,977 ops in `FP32`) and TensorRT's `BF16` flag clears parity and reaches `1,150.1` images per second at batch 8 (`6.44x` faster than eager `FP32`).

![Calibration and TensorRT Summary](assets/benchmark_summary.png)
*Left: defect recall for per-product (Mondrian) vs global (pooled) thresholds. Middle: empirical normal FAR against target `alpha` on VisA (green) and MVTec AD (orange). Right: batch-1 A100 forward-pass latency across runtimes, including the TensorRT `FP16` `NaN` failure.*

## Where this stands and its tradeoffs

This codebase is a standalone PyTorch reference implementation, built without `anomalib` so the `Dinomaly` decoder and the TensorRT `BF16` export path stay small and easy to inspect. It runs on local folders of images (`--normal-dir`), and it still sits a few clear steps away from a live factory deployment.

On a single-product batch line, isolated per-product models are safer and swap in milliseconds. Sharing one model with per-product cutoffs only pays off on high-mix lines or multi-camera edge boxes where keeping dozens of separate TensorRT engines in GPU memory is the bottleneck. That setup also depends on a barcode scanner or factory controller (PLC) supplying the product ID for each frame; without one, `defect-inspect` falls back to the pooled threshold.

Comparing per-product thresholds against a pooled cutoff mainly shows that unified anomaly scores sit on different scales across products. Against a plain per-product percentile at `n=200` (`alpha=0.05`), split-conformal shifts the cutoff by one sample (`191` vs `190`) to give a finite-sample coverage guarantee and a feasibility check (`n >= 19` for `alpha=0.05`). The saved benchmark JSONs record aggregate FAR and omit worst-case per-class FAR, and we have not yet separated whether MVTec's `2.1x` overshoot comes from capture shift or near-duplicate overlap between `D_fit` and `D_cal`.

Native `BF16` requires an Ampere or newer GPU (`A100`, `L4`, or `Jetson Orin`; older Turing `T4` GPUs lack hardware `BF16` Tensor Cores). End-to-end latency will also be much higher than the `1.99 ms` A100 forward pass because CPU image decoding and resizing dominate unless you move them onto the GPU with nvJPEG or DALI. Resizing 2,000 to 5,000 pixel camera frames down to `392x392` (`28x28` patches) will miss tiny sub-millimeter flaws unless you add tiling or a two-stage crop.

## Setup and usage

Requires Python 3.11 or newer.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev,export]"
pytest -q
```

Install `tensorrt` separately on a CUDA host (such as `pip install tensorrt-cu12`) to build or run `.engine` files. Without TensorRT, pass `--backend pytorch` or `--backend onnx` to `defect-inspect`.

Download MVTec AD or VisA into `dataset/`, or pass `--normal-dir path/to/normal_images` to train on your own folder. `split_normal_calibration` uses a fixed seed (`42`), so passing the same `--cal-fraction` to `defect-train` and `defect-calibrate` keeps the training and calibration splits disjoint:

```bash
# 1. Train a unified or per-class model (pass multiple names to --categories for multi-SKU)
defect-train --dataset mvtec --data-root dataset/mvtec --categories bottle --cal-fraction 0.5 --iters 500 --out artifacts/bottle.pt

# 2. Calibrate pass/fail thresholds (add --mondrian for per-product cutoffs)
defect-calibrate --checkpoint artifacts/bottle.pt --dataset mvtec --data-root dataset/mvtec --categories bottle --cal-fraction 0.5 --alpha 0.05 --out artifacts/bottle_conformal.json

# 3. Export to ONNX and TensorRT 11 BF16 with a PyTorch FP32 parity check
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
