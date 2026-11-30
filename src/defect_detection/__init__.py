from defect_detection.backbones import (
    BACKBONE_SPECS,
    CNNFeatureExtractor,
    DINOv2FeatureExtractor,
    build_feature_extractor,
    resolve_torch_device,
)
from defect_detection.conformal import (
    AnomalyConformalGuard,
    ConformalCalibrationResult,
    MondrianConformalGuard,
    ShiftDetectionResult,
    calibrate_split_conformal,
    detect_score_shift,
    evaluate_conformal_guard,
    recalibrate_rolling_window,
)
from defect_detection.models import (
    AnomalyPrediction,
    DinomalyConfig,
    DinomalyModel,
    PatchCoreConfig,
    PatchCoreModel,
    train_dinomaly,
)

__version__ = "0.3.0"

__all__ = [
    "BACKBONE_SPECS",
    "AnomalyConformalGuard",
    "AnomalyPrediction",
    "CNNFeatureExtractor",
    "ConformalCalibrationResult",
    "DINOv2FeatureExtractor",
    "DinomalyConfig",
    "DinomalyModel",
    "MondrianConformalGuard",
    "PatchCoreConfig",
    "PatchCoreModel",
    "ShiftDetectionResult",
    "__version__",
    "build_feature_extractor",
    "calibrate_split_conformal",
    "detect_score_shift",
    "evaluate_conformal_guard",
    "recalibrate_rolling_window",
    "resolve_torch_device",
    "train_dinomaly",
]
