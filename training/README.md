# Cloud GPU Training & TensorRT Benchmark (Colab A100 / L4)

All training, calibration, and TensorRT export code lives in `src/defect_detection/` and `training/run_colab_v3.py`. Checkpoints and per-stage JSON outputs write atomically to Google Drive so interrupted sessions resume from the last completed stage.

## Run on Google Colab (A100 40GB or L4 24GB)

Paste these 3 cells into a Colab GPU runtime:

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
!git clone -b v3-cutover https://github.com/lindsay-cheng/defect-detection.git /content/defect-detection
%cd /content/defect-detection
!pip install -q -e ".[dev,export]" tensorrt-cu12 onnxruntime-gpu
```

```bash
!python training/run_colab_v3.py \
  --data-root /content/data \
  --out-dir /content/drive/MyDrive/defect-detection-v3 \
  --stage all
```

## Stages

Run individual stages with `--stage smoke|mvtec|visa|tensorrt`:
- `smoke`: 2-class (`bottle`, `screw`) Dinomaly pre-flight check (~5 min)
- `mvtec`: 15-class MVTec AD 2x2 (`PatchCore` vs `Dinomaly`, unified vs per-class) + Protocol B 50/50 Mondrian vs Pooled conformal
- `visa`: 12-class VisA (`split_csv/1cls.csv`) unified Dinomaly + `pcb1`/`macaroni2` ablations + PatchCore + Protocol B `n_cal=200` conformal (`alpha in {0.01, 0.05, 0.10}`)
- `tensorrt`: ONNX Opset 17 export + TensorRT FP16 (`OBEY_PRECISION_CONSTRAINTS`, FP32-protected LayerNorm & LinearAttention2) parity and latency benchmark vs PyTorch Eager and `torch.compile`
