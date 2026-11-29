from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from defect_detection.anomaly.backbone import PatchFeatureExtractor, resolve_torch_device

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class PatchCoreConfig:
    backbone_name: str = "wide_resnet50_2"
    resize_size: int = 256
    image_size: int = 224
    coreset_ratio: float = 0.10
    num_neighbors: int = 9
    projection_dim: int = 128
    gaussian_sigma: float = 4.0
    patch_pool_size: int = 3
    output_dim: int | None = None
    score_top_m: int = 1
    seed: int = 42


@dataclass
class PatchCorePrediction:
    image_score: float
    anomaly_map: np.ndarray


def preprocess_bgr_image(
    image_bgr: np.ndarray,
    resize_size: int = 256,
    image_size: int = 224,
    center_crop: bool = True,
) -> np.ndarray:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if center_crop and resize_size > image_size:
        resized = cv2.resize(rgb, (resize_size, resize_size), interpolation=cv2.INTER_AREA)
        offset = (resize_size - image_size) // 2
        cropped = resized[offset : offset + image_size, offset : offset + image_size]
    else:
        cropped = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    normalized = (cropped.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1)), dtype=np.float32)


def greedy_coreset_indices(
    features: np.ndarray,
    ratio: float,
    projection_dim: int = 128,
    seed: int = 42,
    device: torch.device | None = None,
) -> np.ndarray:
    num_samples, feat_dim = features.shape
    if ratio >= 1.0 or num_samples <= 1:
        return np.arange(num_samples, dtype=np.int64)
    target_count = max(1, min(num_samples, int(round(num_samples * ratio))))

    run_device = device if device is not None else torch.device("cpu")
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).to(run_device)

    if projection_dim > 0 and projection_dim < feat_dim:
        scale = np.float32(1.0 / np.sqrt(float(projection_dim)))
        proj_np = rng.standard_normal((feat_dim, projection_dim)).astype(np.float32) * scale
        proj = torch.from_numpy(proj_np).to(run_device)
        z = x @ proj
    else:
        z = x

    z_sq = (z * z).sum(dim=1)
    selected = np.empty(target_count, dtype=np.int64)
    first_idx = int(rng.integers(0, num_samples))
    selected[0] = first_idx

    center = z[first_idx]
    min_dist_sq = torch.clamp(z_sq + z_sq[first_idx] - 2.0 * (z @ center), min=0.0)
    min_dist_sq[first_idx] = -1.0

    for step in range(1, target_count):
        next_idx = int(torch.argmax(min_dist_sq).item())
        selected[step] = next_idx
        center = z[next_idx]
        dist_sq = torch.clamp(z_sq + z_sq[next_idx] - 2.0 * (z @ center), min=0.0)
        min_dist_sq = torch.minimum(min_dist_sq, dist_sq)
        min_dist_sq[next_idx] = -1.0

    return selected


def _pairwise_l2_distances(
    queries: torch.Tensor,
    bank: torch.Tensor,
    bank_sq: torch.Tensor,
) -> torch.Tensor:
    q_sq = (queries * queries).sum(dim=1, keepdim=True)
    dist_sq = torch.clamp(q_sq + bank_sq.unsqueeze(0) - 2.0 * (queries @ bank.t()), min=0.0)
    return torch.sqrt(dist_sq + 1e-12)


class PatchCoreModel:
    def __init__(
        self,
        config: PatchCoreConfig | None = None,
        pretrained: bool = True,
        device: str | None = None,
    ) -> None:
        self.config = config if config is not None else PatchCoreConfig()
        self.device = resolve_torch_device(device)
        self.extractor = PatchFeatureExtractor(
            backbone_name=self.config.backbone_name,
            pretrained=pretrained,
            patch_pool_size=self.config.patch_pool_size,
            output_dim=self.config.output_dim,
        ).to(self.device)
        self.memory_bank: np.ndarray | None = None
        self._bank_tensor: torch.Tensor | None = None
        self._bank_sq: torch.Tensor | None = None
        self.patch_grid_shape: tuple[int, int] | None = None

    def set_memory_bank(self, memory_bank: np.ndarray, patch_grid_shape: tuple[int, int]) -> None:
        arr = np.ascontiguousarray(memory_bank, dtype=np.float32)
        self.memory_bank = arr
        self.patch_grid_shape = patch_grid_shape
        self._bank_tensor = torch.from_numpy(arr).to(self.device)
        self._bank_sq = (self._bank_tensor * self._bank_tensor).sum(dim=1)

    @torch.no_grad()
    def extract_feature_maps(
        self,
        batch_nchw: np.ndarray,
        batch_size: int = 16,
        external_extractor: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        if external_extractor is not None:
            return external_extractor(batch_nchw)
        chunks = []
        total = batch_nchw.shape[0]
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            tensor = torch.from_numpy(batch_nchw[start:end]).to(self.device)
            feat = self.extractor(tensor)
            chunks.append(feat.detach().cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def fit_from_tensors(self, train_nchw: np.ndarray, batch_size: int = 16) -> int:
        feature_maps = self.extract_feature_maps(train_nchw, batch_size=batch_size)
        n, c, hp, wp = feature_maps.shape
        patches = np.transpose(feature_maps, (0, 2, 3, 1)).reshape(n * hp * wp, c)
        indices = greedy_coreset_indices(
            patches,
            ratio=self.config.coreset_ratio,
            projection_dim=self.config.projection_dim,
            seed=self.config.seed,
            device=self.device,
        )
        self.set_memory_bank(patches[indices], (hp, wp))
        return int(indices.shape[0])

    @torch.no_grad()
    def score_feature_maps(
        self,
        feature_maps: np.ndarray,
        compute_maps: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if self._bank_tensor is None or self._bank_sq is None:
            raise RuntimeError("PatchCoreModel must be fitted before scoring")

        n, c, hp, wp = feature_maps.shape
        patches_np = np.ascontiguousarray(
            np.transpose(feature_maps, (0, 2, 3, 1)).reshape(n * hp * wp, c),
            dtype=np.float32,
        )
        queries = torch.from_numpy(patches_np).to(self.device)
        k = min(self.config.num_neighbors, int(self._bank_tensor.shape[0]))

        min_dists = torch.empty((n * hp * wp,), dtype=torch.float32, device=self.device)
        topk_dists = torch.empty((n * hp * wp, k), dtype=torch.float32, device=self.device)

        query_chunk = 784
        bank_chunk = 8192
        num_bank = int(self._bank_tensor.shape[0])

        for q_start in range(0, queries.shape[0], query_chunk):
            q_end = min(q_start + query_chunk, queries.shape[0])
            q_slice = queries[q_start:q_end]
            running_topk: torch.Tensor | None = None

            for b_start in range(0, num_bank, bank_chunk):
                b_end = min(b_start + bank_chunk, num_bank)
                dmat = _pairwise_l2_distances(
                    q_slice,
                    self._bank_tensor[b_start:b_end],
                    self._bank_sq[b_start:b_end],
                )
                chunk_k = min(k, b_end - b_start)
                chunk_vals, _ = torch.topk(dmat, k=chunk_k, dim=1, largest=False, sorted=True)
                if running_topk is None:
                    running_topk = chunk_vals
                else:
                    merged = torch.cat([running_topk, chunk_vals], dim=1)
                    running_topk, _ = torch.topk(merged, k=k, dim=1, largest=False, sorted=True)

            assert running_topk is not None
            min_dists[q_start:q_end] = running_topk[:, 0]
            topk_dists[q_start:q_end] = running_topk

        min_grid = min_dists.reshape(n, hp * wp)
        topk_grid = topk_dists.reshape(n, hp * wp, k)

        if self.config.score_top_m > 1:
            top_m = min(self.config.score_top_m, hp * wp)
            top_patch_vals, _ = torch.topk(min_grid, k=top_m, dim=1, largest=True, sorted=False)
            scores = top_patch_vals.mean(dim=1).detach().cpu().numpy().astype(np.float32)
        else:
            max_patch_idx = torch.argmax(min_grid, dim=1)
            batch_indices = torch.arange(n, device=self.device)
            max_patch_topk = topk_grid[batch_indices, max_patch_idx]
            s_star = max_patch_topk[:, 0]

            if k > 1:
                shifted = max_patch_topk - max_patch_topk.max(dim=1, keepdim=True).values
                exp_vals = torch.exp(shifted)
                weight = 1.0 - exp_vals[:, 0] / exp_vals.sum(dim=1)
                scores = (weight * s_star).detach().cpu().numpy().astype(np.float32)
            else:
                scores = s_star.detach().cpu().numpy().astype(np.float32)

        if not compute_maps:
            return scores, None

        raw_maps = min_grid.reshape(n, hp, wp).detach().cpu().numpy().astype(np.float32)
        target = self.config.image_size
        out_maps = np.empty((n, target, target), dtype=np.float32)
        for i in range(n):
            up = cv2.resize(raw_maps[i], (target, target), interpolation=cv2.INTER_LINEAR)
            if self.config.gaussian_sigma > 0.0:
                up = gaussian_filter(up, sigma=self.config.gaussian_sigma).astype(np.float32)
            out_maps[i] = up
        return scores, out_maps

    def predict_tensors(
        self,
        batch_nchw: np.ndarray,
        batch_size: int = 16,
        compute_maps: bool = True,
        external_extractor: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        feat_maps = self.extract_feature_maps(
            batch_nchw,
            batch_size=batch_size,
            external_extractor=external_extractor,
        )
        return self.score_feature_maps(feat_maps, compute_maps=compute_maps)

    def predict_bgr(
        self,
        image_bgr: np.ndarray,
        center_crop: bool = False,
        compute_map: bool = True,
        external_extractor: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> PatchCorePrediction:
        tensor = preprocess_bgr_image(
            image_bgr,
            resize_size=self.config.resize_size,
            image_size=self.config.image_size,
            center_crop=center_crop,
        )[None, ...]
        scores, maps = self.predict_tensors(
            tensor,
            batch_size=1,
            compute_maps=compute_map,
            external_extractor=external_extractor,
        )
        amap = maps[0] if maps is not None else np.zeros((0, 0), dtype=np.float32)
        return PatchCorePrediction(image_score=float(scores[0]), anomaly_map=amap)

    def save(self, path: str | Path) -> Path:
        if self.memory_bank is None or self.patch_grid_shape is None:
            raise RuntimeError("Cannot save unfitted PatchCoreModel")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cfg = asdict(self.config)
        np.savez_compressed(
            out,
            memory_bank=self.memory_bank,
            patch_grid_shape=np.array(self.patch_grid_shape, dtype=np.int64),
            backbone_name=np.array(cfg["backbone_name"]),
            resize_size=np.array(cfg["resize_size"], dtype=np.int64),
            image_size=np.array(cfg["image_size"], dtype=np.int64),
            coreset_ratio=np.array(cfg["coreset_ratio"], dtype=np.float64),
            num_neighbors=np.array(cfg["num_neighbors"], dtype=np.int64),
            projection_dim=np.array(cfg["projection_dim"], dtype=np.int64),
            gaussian_sigma=np.array(cfg["gaussian_sigma"], dtype=np.float64),
            patch_pool_size=np.array(cfg["patch_pool_size"], dtype=np.int64),
            output_dim=np.array(
                -1 if cfg["output_dim"] is None else cfg["output_dim"], dtype=np.int64
            ),
            score_top_m=np.array(cfg["score_top_m"], dtype=np.int64),
            seed=np.array(cfg["seed"], dtype=np.int64),
        )
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        pretrained: bool = True,
        device: str | None = None,
    ) -> PatchCoreModel:
        data = np.load(path, allow_pickle=False)
        out_dim_raw = int(data["output_dim"].item())
        score_top_m = int(data["score_top_m"].item()) if "score_top_m" in data else 1
        cfg = PatchCoreConfig(
            backbone_name=str(data["backbone_name"].item()),
            resize_size=int(data["resize_size"].item()),
            image_size=int(data["image_size"].item()),
            coreset_ratio=float(data["coreset_ratio"].item()),
            num_neighbors=int(data["num_neighbors"].item()),
            projection_dim=int(data["projection_dim"].item()),
            gaussian_sigma=float(data["gaussian_sigma"].item()),
            patch_pool_size=int(data["patch_pool_size"].item()),
            output_dim=None if out_dim_raw < 0 else out_dim_raw,
            score_top_m=score_top_m,
            seed=int(data["seed"].item()),
        )
        model = cls(config=cfg, pretrained=pretrained, device=device)
        grid = tuple(int(v) for v in data["patch_grid_shape"].tolist())
        model.set_memory_bank(data["memory_bank"], (grid[0], grid[1]))
        return model
