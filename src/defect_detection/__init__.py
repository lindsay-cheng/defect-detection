from defect_detection.backbones import (
    DINOV2_TIMM_NAMES,
    DINOv2FeatureExtractor,
    resolve_torch_device,
)
from defect_detection.conformal import (
    AnomalyConformalGuard,
    ConformalCalibrationResult,
    MondrianConformalGuard,
    calibrate_split_conformal,
    evaluate_conformal_guard,
)
from defect_detection.models import (
    AnomalyPrediction,
    DinomalyConfig,
    DinomalyModel,
    train_dinomaly,
)

__version__ = "0.3.0"

__all__ = [
    "DINOV2_TIMM_NAMES",
    "AnomalyConformalGuard",
    "AnomalyPrediction",
    "ConformalCalibrationResult",
    "DINOv2FeatureExtractor",
    "DinomalyConfig",
    "DinomalyModel",
    "MondrianConformalGuard",
    "__version__",
    "calibrate_split_conformal",
    "evaluate_conformal_guard",
    "resolve_torch_device",
    "train_dinomaly",
]
