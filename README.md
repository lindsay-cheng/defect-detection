# Real-time bottle defect detection

Experimental project. Built on ~300 self-annotated images as a testbed for dataset collection, model training, runtime benchmarking, and tracking. Not meant to be a system for real production settings.

<div align="center">
  <a href="https://youtu.be/zSFzK_-4PTk">
    <img src="assets/thumbnail.jpg" alt="Demo video" width="600">
  </a>
  <p><em>Click to watch the real-time tracking demo</em></p>
</div>

## What it does

I collected and labeled roughly 300 images across four classes (`good`, `low_water`, `no_cap`, `no_label`) using Roboflow and trained a `YOLO11s` detector for 150 epochs on an 80/20 stratified split (`97.7%` mAP@0.5 and `93.1%` mAP@0.5-0.95 on the 56-image validation set).

During live video playback, `ByteTrack` assigns a persistent ID to each bottle as it moves across the frame, and a thread-safe SQLite worker logs each crossing to `database/defects.db` alongside a cropped snapshot in `detections/`.

## Runtime and tracking fixes

Running the initial PyTorch CPU pipeline on a 924-frame test clip (`assets/video5.mov`) on an Apple M4 MacBook Air exposed two problems: throughput sat at `10.6 FPS`, and per-frame class predictions flickered for the same tracked bottle right as it crossed the counting line. Full benchmark tables and reproduction commands live in [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

### CoreML FP16 export on Apple Silicon

I exported the trained `YOLO11s` weights to CoreML (`fp16` and 8-bit weight-palettized) and ONNX, then timed 300 frames after 30 warmup frames (3 runs per setup):

| Config | Size MB | mAP@0.5 | mAP@0.5-0.95 | Engine p50 ms | Engine p95 ms | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch `.pt` @640 (CPU) | 18.29 | 0.9950 | 0.9502 | 70.60 | 98.40 | 14.2 |
| PyTorch `.pt` @640 (MPS) | 18.29 | 0.9950 | 0.9502 | 31.82 | 45.43 | 31.2 |
| **CoreML FP16 @640** | 18.17 | 0.9950 | 0.9567 | **16.15** | 20.86 | **62.4** |
| CoreML INT8 @640 (`w8a16`) | 9.25 | 0.9950 | 0.9529 | 16.10 | 19.69 | 62.8 |
| ONNX FP32 @640 (CPU) | 36.21 | 0.9950 | 0.9551 | 94.08 | 126.44 | 10.6 |

End to end through the full pipeline (video decode, tracking, centerline checks, SQLite logging, and frame drawing), CoreML `FP16` runs at `40.3 FPS` versus `10.6 FPS` on PyTorch CPU (`3.8x` faster). ONNX Runtime on CPU was slower than PyTorch CPU (`94.08 ms` vs `70.60 ms`), so CoreML `FP16` is the default when exported.

### Zone-gated track label stabilization

`ByteTrack` keeps track IDs stable across frames, while the class label still changes whenever the detector flickers. On `video5.mov`, 13 of 24 tracks changed class at least once (56 switches total, with 6 switches within 10 frames of a crossing).

`TrackLabelStabilizer` accumulates confidence-weighted votes per track and locks the label once the bottle enters a centerline evidence band (within 15% of frame width around the line). Ignoring frames near the edges of the video avoids committing a bottle to `good` while it is still partially occluded.

| Metric (`video5.mov`, conf 0.5) | Baseline | Stabilized |
| --- | ---: | ---: |
| Crossings detected / expected | 5 / 5 | 5 / 5 |
| Tracks changing class | 13 / 24 | 10 / 24 |
| Total class switches | 56 | 31 |
| Switches within 10 frames of a crossing | 6 | **0** |

### Confidence abstention threshold

To avoid logging low-confidence guesses as confirmed defects, crossings below a calibrated confidence threshold (`tau = 0.918`, fit on a 28-image holdout split) are logged as `UNCERTAIN` instead of a guessed defect class.

## Limitations

The dataset is small (~300 photos from a single desk setup and 56 validation images), so accuracy differences under ~1.5 points are noise and the model will not generalize to new bottles or factory lighting. The label stabilizer constants were tuned on a single video clip, and the latency numbers measure short bursts on a fanless MacBook Air before thermal throttling.

## Setup and usage

Requires Python 3.11 or newer.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

Run the Tkinter GUI or CLI:

```bash
defect-gui
defect-detect --model model/weights/best.pt --source 0
```

Export CoreML or ONNX weights locally (`benchmarks/models/` is gitignored):

```bash
python benchmarks/export_models.py
defect-detect --model benchmarks/models/best_fp16.mlpackage --source 0
```

Export logged defects from SQLite (`database/defects.db`) to CSV:

```bash
defect-db export
```

## Layout

```text
src/defect_detection/
  config.py               YAML/dataclass config and model path resolution
  constants.py            shared class names and database keys
  video.py                OpenCV video capture helper
  inference/engine.py     YOLO model loading and ByteTrack tracking
  inspection/inspector.py centerline crossing, counting, and TrackLabelStabilizer
  inspection/pipeline.py  end-to-end loop, SQLite writes, crop saving, annotation
  inspection/annotator.py bounding boxes, labels, and centerline drawing
  storage/database.py     thread-safe SQLite logging worker
  cli/detect.py           defect-detect CLI
  cli/db_utils.py         defect-db CLI (export, stats, clear)
  gui/app.py              defect-gui Tkinter app
```
