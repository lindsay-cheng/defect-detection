# Industrial visual anomaly detection

On a factory line that builds dozens of different parts under a fixed camera, collecting photos of good parts is easy. Collecting examples of every defect is much harder, because defects are rare and new failure modes show up without warning. The goal of this project is to detect defects using only defect-free photos, pick a pass/fail threshold per product without labeled defects, and export the model to fast TensorRT inference without silent precision bugs.

This repository is a standalone PyTorch implementation of [Dinomaly](https://arxiv.org/abs/2405.14325) (CVPR 2025) paired with per-class conformal calibration and TensorRT 11 `BF16` export, evaluated on MVTec AD (15 classes) and VisA (12 classes). One shared model reaches `98.95%` Image AUROC on MVTec AD and `96.87%` on VisA, per-class thresholds add `+7.5` points of recall on VisA over a global cutoff, and TensorRT `BF16` runs in `1.99 ms` on an NVIDIA A100 (`3.1x` faster than `torch.compile`).

![MVTec AD Bottle Defect Heatmaps](assets/defect_heatmaps.png)
*MVTec AD `bottle` test images run through `Dinomaly` with per-class calibration (`alpha=0.05`, threshold `tau=0.142`). From left to right: input photo, ground-truth defect mask, anomaly heatmap, and final overlay with the pass or reject decision.*

## How it works

### Learning normal without defect labels

Each `392x392` image passes through a frozen `DINOv2` backbone (`dinov2_vits14_reg`), which turns the photo into a `28x28` grid of patch features. `Dinomaly` passes those features through a noisy dropout bottleneck and an 8-block linear-attention decoder whose job is to rebuild the original patches. Dropout and linear attention keep the decoder from learning a trivial copy shortcut, so it rebuilds normal surfaces cleanly and makes errors on scratches, dents, or missing parts. The reconstruction error at each patch forms the defect heatmap, and the mean of the highest-error patches gives the image score.

### Turning a score into a pass or fail decision

A raw anomaly score means little on its own, and normal screws sit on a different score scale than normal circuit boards inside the same model. A single global threshold is too loose for one product and too tight for another. To set usable cutoffs without defect labels, `conformal.py` holds out a clean slice of normal photos that the model never trained on, scores them, and picks a separate cutoff per class for a target false-alarm rate (`alpha`).

### Compiling to TensorRT without silent precision bugs

Exporting a Vision Transformer to TensorRT `FP16` is fast and easy to break silently. On an A100, our `FP16` engine ran in `2.40 ms` while outputting `NaN`. Because `export.py` compares every compiled engine against PyTorch `FP32` (`max_abs_diff <= 0.01`), it caught the `NaN` immediately. Switching to `BF16` keeps `FP32`'s wide exponent range, stays within `0.0020` max absolute error of PyTorch `FP32`, and finishes in `1.99 ms` at batch 1.

## Results (NVIDIA A100)

Full JSON logs are in `benchmarks/results/`.

### Detection (unified `Dinomaly`, 27 classes)

| Dataset | Image AUROC | Pixel AUROC |
| --- | ---: | ---: |
| MVTec AD (15 classes) | 98.95% | 98.32% |
| VisA (12 classes) | 96.87% | 98.79% |

### Per-class vs global calibration (`alpha = 0.05`)

| Dataset | Per-class Recall | Global Recall | Recall gain | Empirical FAR |
| --- | ---: | ---: | ---: | ---: |
| VisA | 81.1% | 73.6% | +7.5 pts | 4.3% |
| MVTec AD | 94.5% | 89.8% | +4.8 pts | 10.7% |

On VisA, the empirical false-alarm rate lands near the 5% target (`4.3%`). On MVTec AD, it overshoots to `10.7%` because the normal training and test splits come from slightly different captures, though per-class thresholds still add `+4.8` points of recall at the same false-alarm rate.

### A100 inference latency (batch 1, `392x392`, GPU forward pass only)

| Runtime | Batch 1 p50 | Parity vs PyTorch FP32 |
| --- | ---: | --- |
| PyTorch Eager (`fp32`) | 14.29 ms | baseline |
| PyTorch `torch.compile` (`bf16`) | 6.08 ms | - |
| TensorRT 11 (`fp16`) | 2.40 ms | FAIL (`NaN`) |
| TensorRT 11 (`bf16`) | 1.99 ms | PASS (`0.0020` max diff) |

![Calibration and TensorRT Summary](assets/benchmark_summary.png)
*Left: defect recall for per-class vs global thresholds. Middle: empirical normal false-alarm rate against target `alpha` on VisA (green) and MVTec AD (orange). Right: batch-1 A100 forward-pass latency across runtimes, including the TensorRT `FP16` `NaN` failure.*

## Tradeoffs

This codebase is a standalone PyTorch reference implementation, built without `anomalib` so the `Dinomaly` decoder, calibration code, and TensorRT `BF16` export path stay small and easy to read.

On a single-product factory line, isolated per-product models are safer and swap in milliseconds. Sharing one unified model with per-class thresholds only pays off on high-mix lines where keeping dozens of separate engines in GPU memory is the bottleneck, and it requires a scanner or controller to supply the product ID for each frame.

Native `BF16` requires an Ampere or newer GPU (`A100`, `L4`, or `Jetson Orin`; older Turing `T4` GPUs lack hardware `BF16` Tensor Cores). Real end-to-end latency will also be higher than the `1.99 ms` GPU forward pass unless image decoding and resizing run on the GPU, and resizing large camera frames down to `392x392` will miss tiny sub-millimeter flaws without tiling.

## Setup

Requires Python 3.11 or newer.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev,export]"
pytest -q
```

Install `tensorrt` separately on a CUDA machine (`pip install tensorrt-cu12`) to build or run `.engine` files. To reproduce the MVTec AD, VisA, and TensorRT benchmarks on a GPU, see [training/README.md](training/README.md).

## Layout

```text
src/defect_detection/
  dinomaly.py   frozen DINOv2 extractor, Dinomaly decoder, hard-mining loss, training loop
  conformal.py  pooled and per-class split-conformal threshold calibration
  export.py     ONNX Opset 17 export, TensorRT 11 builder, parity check, latency timing
  datasets.py   MVTec AD and VisA loaders and normal calibration splits
  metrics.py    Image and Pixel AUROC
training/
  run_benchmarks.py       MVTec AD, VisA, conformal, and TensorRT benchmark script
  colab_benchmarks.ipynb  Colab A100/L4 launcher
```
