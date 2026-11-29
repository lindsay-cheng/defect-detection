# Industrial Visual Anomaly Detection

PyTorch visual anomaly detection library (`PatchCore` and `Dinomaly`) with split-conformal risk control and ONNX / TensorRT FP16 deployment, targeting MVTec AD (15 classes) and VisA (12 multi-instance classes).

## Architecture

- **Shared representation:** Frozen `timm` `vit_small_patch14_reg4_dinov2.lvd142m` (`28x28` patch grid at `392x392`, intermediate blocks `[2..5]` and `[6..9]`, stripping CLS + 4 register tokens), plus `wide_resnet50_2` and `resnet18` CNN baselines.
- **PatchCore (Roth et al., CVPR 2022):** Zero-training memory bank with Johnson-Lindenstrauss projection, greedy minimax coreset subsampling, class-balanced 2-stage stratified coreset (per-class coreset merged into one unified bank), and 2D-chunked exact L2 k-NN.
- **Dinomaly (Guo et al., CVPR 2025):** Trained noisy bottleneck MLP (`drop=0.2`), 8 `LinearAttention2` decoder blocks (FP32-upcast `LayerNorm` and attention reductions to prevent `fp16`/`bf16` overflow), hard-mining cosine loss (`p_final=0.9`), vendored `StableAdamW`, and frozen-encoder feature caching.
- **Dual-protocol split-conformal calibration:**
  - *Protocol A (paper parity):* Full `D_train` for Image-AUROC, Pixel-AUROC, AUPRO@0.30, and F1-max.
  - *Protocol B (leak-free calibration):* Disjoint split of `D_train = D_fit + D_cal` (keeping `D_test` untouched): `50/50` on MVTec AD (`n_cal in [30, 195]`, valid for `alpha in {0.10, 0.05}`) and `n_cal = 200` on VisA (valid down to `alpha = 0.01`), supporting both **Mondrian (per-class)** and **Pooled** guards.
- **Deployment:** Static-shape ONNX Opset 17 export (`dynamo=False`) and NVIDIA TensorRT FP16 engine builder (`tensorrt-cu12`) using `OBEY_PRECISION_CONSTRAINTS` to lock `LayerNorm`, `LinearAttention2` MatMul/Reduce/Div, and final cosine norm layers in FP32, gated on `max_abs_error <= 1e-2` vs PyTorch FP32.

## Measured local baseline (MVTec AD `bottle`, Apple M4 MPS)

Raw JSON: `benchmarks/results/v3_mvtec_bottle_local.json` and `benchmarks/results/patchcore_mvtec_bottle.json`.

| Model | Backbone | Protocol A Image AUROC | Pixel AUROC | AUPRO@0.30 | F1-max | Protocol B (`50/50`, `n_cal=104`, `alpha=0.05`) FAR / Recall |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `PatchCore` (1% bank, 1,639 patches) | `wide_resnet50_2` | 1.0000 | 0.9856 | - | 1.0000 | - |
| `PatchCore` (1% bank, 1,639 patches) | `dinov2_vits14_reg` | 1.0000 | 0.9864 | 0.9601 | 1.0000 | 0.00 (0/20) / 1.00 (63/63) |
| `Dinomaly` (200 iters) | `dinov2_vits14_reg` | 1.0000 | **0.9879** | **0.9669** | 1.0000 | 0.10 (2/20) / 1.00 (63/63) |

- **Dinomaly ONNX Opset 17 parity (`b=1`, 128.53 MB):** `score_max_abs_diff = 0.0`, `grid_max_abs_diff = 2e-6`, `grid_mse = 0.0` vs PyTorch FP32.
- **Dinomaly Apple M4 MPS latency (`b=1`, synchronized):** `111.17 ms` p50, `148.48 ms` p95 (`9.0 FPS`).
- Run the full 27-class MVTec AD + VisA 2x2 matrix and NVIDIA L4/A100 TensorRT FP16 benchmarks via `training/run_colab_v3.py` (see `training/README.md`).

## Layout

```text
src/defect_detection/
  config.py          EngineConfig dataclass + YAML loader
  logging.py         logging setup
  datasets.py        MVTec AD (448->392) and VisA (split_csv/1cls.csv, 392x392, mask > 0) loaders
  backbones.py       DINOv2-ViT-S/14-reg, WideResNet50-2, ResNet18 feature extractors
  conformal.py       pooled and Mondrian split-conformal calibration + guards
  export.py          ONNX Opset 17 export, TensorRT FP16 builder, parity + latency harness
  metrics.py         Image-AUROC, Pixel-AUROC, AUPRO@0.30, F1-max
  cli.py             defect-train, defect-calibrate, defect-export, defect-bench, defect-inspect
  models/
    patchcore.py     PatchCore (coreset, stratified unified coreset, chunked k-NN, .npz I/O)
    dinomaly.py      Dinomaly (noisy bottleneck, FP32-safe LinearAttention2, StableAdamW, .pt I/O)
training/
  run_colab_v3.py    resumable 27-class MVTec AD + VisA + TensorRT FP16 sweep
  README.md          Colab A100/L4 launch commands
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
defect-export --checkpoint artifacts/bottle.pt --onnx-out artifacts/bottle_b1.onnx --engine-out artifacts/bottle_b1_fp16.engine
defect-bench --model-type dinomaly --checkpoint artifacts/bottle.pt --dataset mvtec --data-root dataset/mvtec --categories bottle --conformal artifacts/bottle_conformal.json
defect-inspect --model-type dinomaly --checkpoint artifacts/bottle.pt --input-dir path/to/images --conformal artifacts/bottle_conformal.json --heatmap-dir artifacts/heatmaps
```

## Prior versions

- `v2-bottle-conveyor`: earlier real-time YOLO11s + ByteTrack + CoreML bottle conveyor app.
