from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from defect_detection.datasets import (
    AnomalyImageDataset,
    discover_mvtec_samples,
    discover_visa_samples,
    load_dataset_arrays,
    split_normal_calibration,
)


def _write_img(path: Path, shape: tuple[int, int, int], val: int = 128) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full(shape, val, dtype=np.uint8)
    cv2.imwrite(str(path), arr)


def _write_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mask.astype(np.uint8))


def test_mvtec_discovery_and_split_calibration(tmp_path: Path) -> None:
    for i in range(6):
        _write_img(tmp_path / "bottle" / "train" / "good" / f"{i:03d}.png", (128, 128, 3))
    _write_img(tmp_path / "bottle" / "test" / "good" / "000.png", (128, 128, 3))
    _write_img(tmp_path / "bottle" / "test" / "broken" / "001.png", (128, 128, 3))
    m = np.zeros((128, 128), dtype=np.uint8)
    m[40:80, 40:80] = 255
    _write_mask(tmp_path / "bottle" / "ground_truth" / "broken" / "001_mask.png", m)

    tr = discover_mvtec_samples(tmp_path, ["bottle"], split="train")
    te = discover_mvtec_samples(tmp_path, ["bottle"], split="test")
    assert len(tr) == 6
    assert len(te) == 2

    fit_s, cal_s = split_normal_calibration(tr, cal_fraction=0.5, seed=42)
    assert len(fit_s) == 3
    assert len(cal_s) == 3
    assert {s.image_path for s in fit_s}.isdisjoint({s.image_path for s in cal_s})

    imgs, masks, labels, cats = load_dataset_arrays(
        te, resize_size=448, image_size=392, center_crop=True
    )
    assert imgs.shape == (2, 3, 392, 392)
    assert masks.shape == (2, 392, 392)
    assert labels.tolist() == [1, 0]
    assert cats == ["bottle", "bottle"]
    assert int(masks[0].sum()) > 0
    assert int(masks[1].sum()) == 0


def test_visa_csv_loader_preserves_border_defects_and_integer_masks(tmp_path: Path) -> None:
    csv_path = tmp_path / "split_csv" / "1cls.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    _write_img(tmp_path / "pcb1" / "Data" / "Images" / "Normal" / "000.png", (100, 150, 3))
    _write_img(tmp_path / "pcb1" / "Data" / "Images" / "Normal" / "001.png", (100, 150, 3))
    _write_img(tmp_path / "pcb1" / "Data" / "Images" / "Anomaly" / "002.png", (100, 150, 3))
    border_mask = np.zeros((100, 150), dtype=np.uint8)
    border_mask[5:20, 2:15] = 2
    _write_mask(tmp_path / "pcb1" / "Data" / "Masks" / "Anomaly" / "002.png", border_mask)

    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["object", "split", "label", "image", "mask"])
        w.writeheader()
        w.writerow(
            {
                "object": "pcb1",
                "split": "train",
                "label": "normal",
                "image": "pcb1/Data/Images/Normal/000.png",
                "mask": "",
            }
        )
        w.writerow(
            {
                "object": "pcb1",
                "split": "test",
                "label": "normal",
                "image": "pcb1/Data/Images/Normal/001.png",
                "mask": "",
            }
        )
        w.writerow(
            {
                "object": "pcb1",
                "split": "test",
                "label": "anomaly",
                "image": "pcb1/Data/Images/Anomaly/002.png",
                "mask": "pcb1/Data/Masks/Anomaly/002.png",
            }
        )

    tr = discover_visa_samples(tmp_path, ["pcb1"], split="train")
    te = discover_visa_samples(tmp_path, ["pcb1"], split="test")
    assert len(tr) == 1
    assert len(te) == 2

    imgs, masks, labels, _ = load_dataset_arrays(
        te, resize_size=392, image_size=392, center_crop=False
    )
    assert imgs.shape == (2, 3, 392, 392)
    assert set(np.unique(masks).tolist()).issubset({0, 1})
    anom_idx = int(np.where(labels == 1)[0][0])
    assert int(masks[anom_idx].sum()) > 0

    empty_mask = np.zeros((100, 150), dtype=np.uint8)
    _write_mask(tmp_path / "pcb1" / "Data" / "Masks" / "Anomaly" / "002.png", empty_mask)
    ds_bad = AnomalyImageDataset(te, resize_size=392, image_size=392, center_crop=False)
    with pytest.raises(RuntimeError, match="Empty post-transform ground truth mask"):
        _ = ds_bad[anom_idx]
