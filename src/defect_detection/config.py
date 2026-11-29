from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class EngineConfig:
    model: str = "dinomaly"
    backbone: str = "dinov2_vits14_reg"
    dataset: str = "mvtec"
    data_root: str | None = None
    resize_size: int = 448
    image_size: int = 392
    center_crop: bool = True
    coreset_ratio: float = 0.01
    max_unified_bank: int = 30000
    conformal_alpha: float = 0.05
    batch_size: int = 16
    device: str | None = None
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> EngineConfig:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        valid = {field.name for field in fields(cls)}
        unknown = set(data) - valid
        if unknown:
            raise TypeError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)
