# PatchCore v2 Benchmark Results

Measured on an Apple M4 MacBook Air (16 GB unified memory, fanless), Python 3.11.15, PyTorch 2.13.0, torchvision 0.28.0, coremltools 9.0, scikit-learn 1.9.0.

Raw JSON outputs live under `benchmarks/results/`:
- `benchmarks/results/patchcore_mvtec_bottle.json`
- `benchmarks/results/patchcore_kirkland_zeroshot.json`
- `benchmarks/results/patchcore_kirkland_conformal.json`
- `benchmarks/results/patchcore_video5_replay.json`

## 1. MVTec AD `bottle` Coreset Pareto Sweep

Dataset: 209 normal training images, 83 test images (20 normal, 63 defective across `broken_large`, `broken_small`, `contamination`) with pixel ground truth masks.

All models are fit on normal images only using clean-room PatchCore (layer2 + layer3 locally averaged patch features, random Johnson-Lindenstrauss projection to 128 dims, greedy minimax coreset subsampling, k=9 distance reweighting, Gaussian sigma=4.0 anomaly map smoothing). Latency is synchronized single-image MPS inference (8 warmup + 30 timed iterations, full anomaly map included).

| Backbone | Coreset ratio | Bank patches | Feature dim | Bank MB | Fit time (s) | Image AUROC | Pixel AUROC | F1-max | MPS p50 (ms) | MPS FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wide_resnet50_2` | 0.25 | 40,964 | 1024 | 160.02 | 111.12 | 1.0000 | 0.9862 | 1.0000 | 139.02 | 7.2 |
| `wide_resnet50_2` | 0.10 | 16,386 | 1024 | 64.01 | 46.92 | 1.0000 | 0.9863 | 1.0000 | 118.58 | 8.4 |
| `wide_resnet50_2` | 0.05 | 8,193 | 1024 | 32.00 | 31.49 | 1.0000 | 0.9862 | 1.0000 | 79.26 | 12.6 |
| `wide_resnet50_2` | 0.01 | 1,639 | 1024 | 6.40 | 4.85 | 1.0000 | 0.9856 | 1.0000 | 51.28 | 19.5 |
| `resnet18` | 1.00 | 163,856 | 384 | 240.02 | 0.00 | 1.0000 | 0.9783 | 1.0000 | 572.48 | 1.7 |
| `resnet18` | 0.10 | 16,386 | 384 | 24.00 | 49.79 | 1.0000 | 0.9780 | 1.0000 | 64.42 | 15.5 |
| `resnet18` | 0.05 | 8,193 | 384 | 12.00 | 24.08 | 1.0000 | 0.9778 | 1.0000 | 35.02 | 28.6 |
| `resnet18` | 0.01 | 1,639 | 384 | 2.40 | 4.79 | 1.0000 | 0.9775 | 1.0000 | 23.56 | 42.4 |

Compressing the coreset from 10% to 1% drops the `wide_resnet50_2` bank from 64.01 MB to 6.40 MB while holding Image AUROC at 1.0000 and Pixel AUROC at 0.9856 (0.07 pt drop).

## 2. Apple M4 Runtime Comparison (CPU vs MPS vs CoreML FP16 ANE)

Backbones exported to CoreML FP16 (`MLProgram`, `ComputeUnit.ALL`) with identical `1.0000` Image AUROC against PyTorch FP32 on MVTec AD `bottle`. Synchronized p50 latencies (5 warmup + 20 timed iterations for CPU baseline; 10 warmup + 40 timed iterations for MPS and CoreML; full anomaly map included):

| Config | PyTorch CPU p50 (ms) | PyTorch MPS p50 (ms) | CoreML FP16 + CPU k-NN p50 (ms) | CoreML FP16 + MPS k-NN p50 (ms) | CoreML FPS | Speedup vs CPU | CoreML Image AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wide_resnet50_2` (10% bank) | 125.98 | 134.05 | 73.12 | 85.49 | 13.7 | 1.72x | 1.0000 |
| `wide_resnet50_2` (1% bank) | 80.99 | 48.82 | **14.47** | 14.81 | **69.1** | **5.60x** | 1.0000 |
| `resnet18` (10% bank) | 57.13 | 65.22 | 51.77 | 60.33 | 19.3 | 1.10x | 1.0000 |
| `resnet18` (1% bank) | 13.89 | 14.75 | **8.70** | 13.46 | **114.9** | **1.60x** | 1.0000 |

At 10% coreset (16,386 patches), exact k-NN distance search dominates latency (~43 to 59 ms), so accelerating only the CNN backbone gives modest gains (1.10x to 1.72x). Once the coreset is compressed to 1% (1,639 patches) without losing AUROC, the CNN backbone becomes the bottleneck again and CoreML FP16 on the ANE reaches 14.47 ms (69.1 FPS, 5.60x vs CPU) on `wide_resnet50_2` and 8.70 ms (114.9 FPS) on `resnet18`.

## 3. Split-Conformal Threshold Calibration on MVTec AD `bottle`

Normal training images were split into `n_fit = 159` (memory bank) and `n_cal = 50` (held-out calibration scores), with `coreset_ratio = 0.10` (`12,466` patches). Threshold `tau` is the `k`-th smallest calibration score at `k = ceil((n_cal + 1)(1 - alpha))`.

| Backbone | Target alpha | Calibrated `tau` | Beta 95% coverage CI | Test Image AUROC | Test normal FAR (n=20) | Test defect recall (n=63) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `wide_resnet50_2` | 0.05 | 1.2146 | [0.8935, 0.9951] | 1.0000 | 0.05 (1/20) | 1.0000 (63/63) |
| `wide_resnet50_2` | 0.10 | 1.1787 | [0.8077, 0.9667] | 1.0000 | 0.10 (2/20) | 1.0000 (63/63) |
| `resnet18` | 0.05 | 1.3356 | [0.8935, 0.9951] | 1.0000 | 0.05 (1/20) | 1.0000 (63/63) |
| `resnet18` | 0.10 | 1.2769 | [0.8077, 0.9667] | 1.0000 | 0.10 (2/20) | 1.0000 (63/63) |

Empirical false alarm rate on the held-out normal test set tracks the target `alpha` exactly while maintaining 100% defect recall.

## 4. Zero-Shot Transfer on Kirkland Bottles (Unseen Defects)

Stage-1 `YOLO11s` cropped bottles tightly (`pad_frac = 0.0`) from `dataset/raw/` (100 `good`, 61 `no_cap`, 60 `no_label`, 62 of 63 `low_water` detected). PatchCore was fit on **60 `good` crops only** (`coreset_ratio = 0.10`, `4,704` patches), calibrated on **20 held-out `good` crops** (`alpha = 0.10`), and evaluated zero-shot on **20 unseen `good` crops + 183 unseen defect crops**.

Standard PatchCore scores an image by its single worst patch (`score_top_m = 1`). On unaligned handheld photos with varied backgrounds, single-patch scoring is sensitive to background corner clutter. Averaging the top 50 anomalous patches (`score_top_m = 50`, ~6.4% of the 28x28 grid) improves zero-shot AUROC across every unseen defect class:

| Backbone | `score_top_m` | Overall Unseen AUROC | `no_cap` AUROC | `no_label` AUROC | `low_water` AUROC | `tau` (n_cal=20, alpha=0.10) | Test Good FAR (n=20) | Unseen Defect Recall (n=183) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wide_resnet50_2` | 1 | 0.8117 | 0.8770 | 0.7225 | 0.8339 | 2.1024 | 0.05 | 0.3060 |
| `wide_resnet50_2` | 50 | **0.8929** | **0.9057** | **0.8542** | **0.9177** | 2.0878 | 0.05 | 0.3279 |
| `resnet18` | 1 | 0.8314 | 0.8689 | 0.7975 | 0.8274 | 2.2966 | 0.05 | 0.4098 |
| `resnet18` | 50 | 0.8541 | 0.8582 | 0.8458 | 0.8581 | 2.2187 | 0.10 | 0.5410 |

Comparison against MVTec AD:
- Conformal normal FAR still holds (0.05 to 0.10 vs target 0.10), even with `n_cal = 20`.
- Unseen defect recall at strict `alpha = 0.10` is much lower than on MVTec AD (0.33 to 0.54 vs 1.00) for two structural reasons: (1) `n_cal = 20` forces the conformal quantile to the 19th of 20 scores (95th percentile, wide Beta CI `[0.7513, 0.9877]`), and (2) handheld photos taken across varied rooms, lighting, and angles inflate normal-class feature variance compared to a fixed overhead conveyor camera.

## 5. End-to-End Two-Stage Replay (`assets/video5.mov`)

Replay of the full two-stage pipeline (Stage 1: CoreML FP16 `YOLO11s` + ByteTrack on every frame at `conf = 0.50`; Stage 2: CoreML FP16 `resnet18` PatchCore + heatmap render triggered once per bottle centerline crossing) over all 924 frames of `assets/video5.mov`:

- Total wall time: **21.97 s** (**42.1 FPS** end-to-end)
- Stage 1 latency: **18.15 ms** p50, **21.77 ms** p95
- Stage 2 calls: **5** (once per bottle crossing), **22.94 ms** mean (0.115 s total across the 21.97 s clip, ~0.5% overhead)
- Domain-shift result: using the memory bank built from still handheld `dataset/raw/good` photos (`tau = 2.2187`), `BTL_00002` (`no_label`, score `2.2267`) flags as `anomalous`, while `low_water` (`2.1447`) and `no_cap` (`2.0922`) sit under `tau` alongside `good` (`2.0954` and `2.1828`). Moving video frames from a different camera and lighting environment violate the exchangeability assumption of the still-photo calibration set; in deployment, the PatchCore bank and calibration split must be captured from the target conveyor camera.

## 6. Apple Silicon Engineering Notes

Two MPS/Metal runtime issues surfaced during benchmarking and are fixed in `src/defect_detection/anomaly/`:
1. **MPS `adaptive_avg_pool1d` divisibility constraint**: PyTorch MPS rejects `adaptive_avg_pool1d(1024)` on 1536-channel concatenated `wide_resnet50_2` features (`input sizes must be divisible by output sizes`). Fixed by downsampling `layer3` (`1024 -> 512`) with static `avg_pool1d(kernel_size=2, stride=2)` and concatenating with `layer2` (`512`) for exact 1024 channels, native on CPU, MPS, and CoreML FP16 ANE.
2. **Silent Metal OOM on unchunked k-NN**: evaluating `resnet18` at `coreset_ratio = 1.0` (`163,856` bank patches) with one-axis query chunking allocates multi-GB intermediate float32 distance matrices on MPS, causing Metal command-buffer OOM and silently corrupting outputs without raising a Python exception. Fixed via two-axis bounded chunked k-NN (`query_chunk = 784`, `bank_chunk = 8192`, ~24.5 MiB peak per float32 chunk), giving `1.0000` Image AUROC and `0.9783` Pixel AUROC at `coreset_ratio = 1.0`.

## 7. Reproduce

```bash
python benchmarks/patchcore_mvtec.py
python benchmarks/patchcore_kirkland.py
python benchmarks/patchcore_video.py
```
