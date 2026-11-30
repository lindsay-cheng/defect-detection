from __future__ import annotations

import csv
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

VISA_CATEGORIES: tuple[str, ...] = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class AnomalySample:
    image_path: Path
    mask_path: Path | None
    label: int
    category: str
    defect_type: str


def preprocess_rgb_array(
    image_rgb: np.ndarray,
    resize_size: int,
    image_size: int,
    center_crop: bool,
) -> np.ndarray:
    pil_img = Image.fromarray(image_rgb)
    if center_crop and resize_size > image_size:
        resized = pil_img.resize((resize_size, resize_size), Image.Resampling.BICUBIC)
        offset = (resize_size - image_size) // 2
        cropped = resized.crop((offset, offset, offset + image_size, offset + image_size))
    else:
        cropped = pil_img.resize((image_size, image_size), Image.Resampling.BICUBIC)
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    normalized = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1)), dtype=np.float32)


def preprocess_bgr_image(
    image_bgr: np.ndarray,
    resize_size: int = 448,
    image_size: int = 392,
    center_crop: bool = True,
) -> np.ndarray:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return preprocess_rgb_array(
        rgb, resize_size=resize_size, image_size=image_size, center_crop=center_crop
    )


def load_binary_mask(
    mask_path: Path | None,
    resize_size: int,
    image_size: int,
    center_crop: bool,
) -> np.ndarray:
    if mask_path is None:
        return np.zeros((image_size, image_size), dtype=np.uint8)
    raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise RuntimeError(f"Failed to read mask: {mask_path}")
    pil_mask = Image.fromarray(raw)
    if center_crop and resize_size > image_size:
        resized = pil_mask.resize((resize_size, resize_size), Image.Resampling.NEAREST)
        offset = (resize_size - image_size) // 2
        cropped = resized.crop((offset, offset, offset + image_size, offset + image_size))
    else:
        cropped = pil_mask.resize((image_size, image_size), Image.Resampling.NEAREST)
    arr = np.asarray(cropped, dtype=np.uint8)
    return (arr > 0).astype(np.uint8)


def load_image_tensor(
    image_path: Path,
    resize_size: int,
    image_size: int,
    center_crop: bool,
) -> np.ndarray:
    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    return preprocess_bgr_image(
        img_bgr,
        resize_size=resize_size,
        image_size=image_size,
        center_crop=center_crop,
    )


def discover_mvtec_samples(
    root: str | Path,
    categories: list[str] | tuple[str, ...] | None = None,
    split: str = "train",
) -> list[AnomalySample]:
    base = Path(root)
    cats = list(categories) if categories is not None else list(MVTEC_CATEGORIES)
    samples: list[AnomalySample] = []
    for cat in cats:
        cat_dir = base / cat
        if not cat_dir.exists():
            raise FileNotFoundError(f"Missing MVTec category directory: {cat_dir}")
        if split == "train":
            good_dir = cat_dir / "train" / "good"
            for p in sorted(good_dir.iterdir()):
                if p.suffix.lower() in IMAGE_EXTS:
                    samples.append(
                        AnomalySample(
                            image_path=p,
                            mask_path=None,
                            label=0,
                            category=cat,
                            defect_type="good",
                        )
                    )
        elif split == "test":
            test_dir = cat_dir / "test"
            gt_dir = cat_dir / "ground_truth"
            for defect_dir in sorted(test_dir.iterdir()):
                if not defect_dir.is_dir():
                    continue
                is_good = defect_dir.name == "good"
                for p in sorted(defect_dir.iterdir()):
                    if p.suffix.lower() not in IMAGE_EXTS:
                        continue
                    mask_path = None if is_good else gt_dir / defect_dir.name / f"{p.stem}_mask.png"
                    if mask_path is not None and not mask_path.exists():
                        raise FileNotFoundError(f"Missing MVTec mask: {mask_path}")
                    samples.append(
                        AnomalySample(
                            image_path=p,
                            mask_path=mask_path,
                            label=0 if is_good else 1,
                            category=cat,
                            defect_type=defect_dir.name,
                        )
                    )
        else:
            raise ValueError(f"Unsupported split: {split}")
    return samples


def discover_visa_samples(
    root: str | Path,
    categories: list[str] | tuple[str, ...] | None = None,
    split: str = "train",
    csv_relpath: str = "split_csv/1cls.csv",
) -> list[AnomalySample]:
    base = Path(root)
    csv_path = base / csv_relpath
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing VisA official split CSV: {csv_path}")
    cat_filter = set(categories) if categories is not None else set(VISA_CATEGORIES)
    train_paths: set[str] = set()
    test_paths: set[str] = set()
    samples: list[AnomalySample] = []

    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cat = row["object"].strip()
            row_split = row["split"].strip().lower()
            img_rel = row["image"].strip()
            mask_rel = row.get("mask", "").strip()
            label_str = row["label"].strip().lower()
            if row_split == "train":
                train_paths.add(img_rel)
            elif row_split == "test":
                test_paths.add(img_rel)
            if cat not in cat_filter or row_split != split:
                continue
            img_path = base / img_rel
            if not img_path.exists():
                raise FileNotFoundError(f"Missing VisA image: {img_path}")
            is_anom = label_str in {"anomaly", "anomalous", "1", "bad"}
            mask_path = base / mask_rel if (is_anom and mask_rel) else None
            if is_anom and (mask_path is None or not mask_path.exists()):
                raise FileNotFoundError(f"Missing VisA mask: {mask_path}")
            samples.append(
                AnomalySample(
                    image_path=img_path,
                    mask_path=mask_path,
                    label=1 if is_anom else 0,
                    category=cat,
                    defect_type="anomaly" if is_anom else "normal",
                )
            )

    overlap = train_paths & test_paths
    if overlap:
        raise RuntimeError(f"VisA train/test split leakage detected: {len(overlap)} shared paths")
    return samples


def discover_folder_samples(
    folder: str | Path,
    category: str = "custom",
    label: int = 0,
) -> list[AnomalySample]:
    base = Path(folder)
    if not base.exists():
        raise FileNotFoundError(f"Missing image directory: {base}")
    samples: list[AnomalySample] = []
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            samples.append(
                AnomalySample(
                    image_path=p,
                    mask_path=None,
                    label=label,
                    category=category,
                    defect_type="normal" if label == 0 else "anomaly",
                )
            )
    return samples


def split_normal_calibration(
    samples: list[AnomalySample],
    cal_fraction: float | None = None,
    cal_count: int | None = None,
    seed: int = 42,
) -> tuple[list[AnomalySample], list[AnomalySample]]:
    if (cal_fraction is None) == (cal_count is None):
        raise ValueError("Provide exactly one of cal_fraction or cal_count")
    by_cat: dict[str, list[AnomalySample]] = {}
    for s in samples:
        if s.label != 0:
            raise ValueError("split_normal_calibration expects normal-only samples")
        by_cat.setdefault(s.category, []).append(s)

    rng = np.random.default_rng(seed)
    fit_samples: list[AnomalySample] = []
    cal_samples: list[AnomalySample] = []
    for cat in sorted(by_cat):
        cat_list = by_cat[cat]
        n = len(cat_list)
        if cal_count is not None:
            n_cal = min(n - 1, cal_count)
        else:
            assert cal_fraction is not None
            n_cal = max(1, min(n - 1, int(round(n * cal_fraction))))
        perm = rng.permutation(n)
        cal_idx = set(perm[:n_cal].tolist())
        for idx, sample in enumerate(cat_list):
            if idx in cal_idx:
                cal_samples.append(sample)
            else:
                fit_samples.append(sample)
    return fit_samples, cal_samples


class AnomalyImageDataset(Dataset):
    def __init__(
        self,
        samples: list[AnomalySample],
        resize_size: int = 448,
        image_size: int = 392,
        center_crop: bool = True,
        verify_anomaly_masks: bool = True,
    ) -> None:
        self.samples = samples
        self.resize_size = resize_size
        self.image_size = image_size
        self.center_crop = center_crop
        self.verify_anomaly_masks = verify_anomaly_masks

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        sample = self.samples[idx]
        image = load_image_tensor(
            sample.image_path,
            resize_size=self.resize_size,
            image_size=self.image_size,
            center_crop=self.center_crop,
        )
        mask = load_binary_mask(
            sample.mask_path,
            resize_size=self.resize_size,
            image_size=self.image_size,
            center_crop=self.center_crop,
        )
        if self.verify_anomaly_masks and sample.label == 1 and int(mask.sum()) == 0:
            raise RuntimeError(
                f"Empty post-transform ground truth mask for anomalous sample: {sample.image_path}"
            )
        return {
            "image": torch.from_numpy(image),
            "mask": torch.from_numpy(mask),
            "label": sample.label,
            "category": sample.category,
            "defect_type": sample.defect_type,
            "path": str(sample.image_path),
        }


def load_dataset_arrays(
    samples: list[AnomalySample],
    resize_size: int = 448,
    image_size: int = 392,
    center_crop: bool = True,
    verify_anomaly_masks: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    ds = AnomalyImageDataset(
        samples=samples,
        resize_size=resize_size,
        image_size=image_size,
        center_crop=center_crop,
        verify_anomaly_masks=verify_anomaly_masks,
    )
    images = np.empty((len(ds), 3, image_size, image_size), dtype=np.float32)
    masks = np.empty((len(ds), image_size, image_size), dtype=np.uint8)
    labels = np.empty((len(ds),), dtype=np.int32)
    categories: list[str] = []
    for i in range(len(ds)):
        item = ds[i]
        images[i] = item["image"].numpy()
        masks[i] = item["mask"].numpy()
        labels[i] = int(item["label"])
        categories.append(str(item["category"]))
    return images, masks, labels, categories


def download_mvtec(
    target_dir: str | Path,
    categories: list[str] | tuple[str, ...] | None = None,
    repo_id: str = "micguida1/mvtech_anomaly_detection",
) -> Path:
    from huggingface_hub import hf_hub_download

    out = Path(target_dir)
    cats = list(categories) if categories is not None else list(MVTEC_CATEGORIES)
    if all((out / c / "train" / "good").exists() for c in cats):
        return out
    out.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download(
        repo_id=repo_id,
        filename="mvtec_anomaly_detection.tar.xz",
        repo_type="dataset",
    )
    with tarfile.open(archive, "r:xz") as tf:
        tf.extractall(out)
    return out


def download_visa(
    target_dir: str | Path,
    tar_url: str = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar",
) -> Path:
    out = Path(target_dir)
    if (out / "split_csv" / "1cls.csv").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    tar_path = out / "VisA_20220922.tar"
    if not tar_path.exists():
        urllib.request.urlretrieve(tar_url, tar_path)
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(out)
    tar_path.unlink(missing_ok=True)
    return out
