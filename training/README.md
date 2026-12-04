# Cloud GPU Training and TensorRT Benchmark (Colab A100 / L4)

All training, calibration, and TensorRT export code lives in `src/defect_detection/` and `training/run_benchmarks.py`. Checkpoints and per-stage JSON outputs write atomically to Google Drive so interrupted sessions resume from the last completed stage.

## Run on Google Colab

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
!git clone https://github.com/lindsay-cheng/defect-detection.git /content/defect-detection
%cd /content/defect-detection
!pip install -q -e ".[dev,export]" tensorrt-cu12 onnxruntime-gpu
```

```bash
!python training/run_benchmarks.py \
  --data-root /content/data \
  --out-dir /content/drive/MyDrive/defect-detection \
  --stage all
```

Run individual stages with `--stage mvtec|visa|tensorrt`.
