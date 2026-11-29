from __future__ import annotations

from pathlib import Path

import pytest

from defect_detection.config import EngineConfig


def test_engine_config_from_yaml_and_unknown_key_rejection(tmp_path: Path) -> None:
    good_yaml = tmp_path / "good.yaml"
    good_yaml.write_text("model: patchcore\nbackbone: wide_resnet50_2\nconformal_alpha: 0.1\n")
    cfg = EngineConfig.from_yaml(good_yaml)
    assert cfg.model == "patchcore"
    assert cfg.backbone == "wide_resnet50_2"
    assert cfg.conformal_alpha == 0.1

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("not_a_field: 123\n")
    with pytest.raises(TypeError, match="unknown config keys"):
        EngineConfig.from_yaml(bad_yaml)
