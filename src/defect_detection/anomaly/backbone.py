from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ResNet18_Weights,
    Wide_ResNet50_2_Weights,
    resnet18,
    wide_resnet50_2,
)


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    raw_channels: int
    output_dim: int


BACKBONE_SPECS: dict[str, BackboneSpec] = {
    "wide_resnet50_2": BackboneSpec(name="wide_resnet50_2", raw_channels=1536, output_dim=1024),
    "resnet18": BackboneSpec(name="resnet18", raw_channels=384, output_dim=384),
}


def resolve_torch_device(preferred: str | None = None) -> torch.device:
    if preferred is not None:
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class PatchFeatureExtractor(nn.Module):
    def __init__(
        self,
        backbone_name: str = "wide_resnet50_2",
        pretrained: bool = True,
        patch_pool_size: int = 3,
        output_dim: int | None = None,
    ) -> None:
        super().__init__()
        if backbone_name not in BACKBONE_SPECS:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
        spec = BACKBONE_SPECS[backbone_name]
        self.backbone_name = backbone_name
        self.output_dim = output_dim if output_dim is not None else spec.output_dim
        self.patch_pool = nn.AvgPool2d(
            kernel_size=patch_pool_size,
            stride=1,
            padding=patch_pool_size // 2,
        )

        if backbone_name == "wide_resnet50_2":
            weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
            net = wide_resnet50_2(weights=weights)
        else:
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = resnet18(weights=weights)

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        f2 = self.layer2(h)
        f3 = self.layer3(f2)
        p2 = self.patch_pool(f2)
        p3 = self.patch_pool(f3)
        p3_up = F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        b, c2, hp, wp = p2.shape
        c3 = p3_up.shape[1]
        if self.output_dim == c2 + c3:
            return torch.cat([p2, p3_up], dim=1)
        if self.output_dim == 2 * c2 and c3 == 2 * c2:
            p3_flat = p3_up.permute(0, 2, 3, 1).reshape(b * hp * wp, 1, c3)
            p3_half = F.avg_pool1d(p3_flat, kernel_size=2, stride=2)
            p3_proj = p3_half.reshape(b, hp, wp, c2).permute(0, 3, 1, 2)
            return torch.cat([p2, p3_proj], dim=1).contiguous()
        cat = torch.cat([p2, p3_up], dim=1)
        c_total = cat.shape[1]
        if c_total % self.output_dim == 0:
            stride = c_total // self.output_dim
            flat = cat.permute(0, 2, 3, 1).reshape(b * hp * wp, 1, c_total)
            pooled = F.avg_pool1d(flat, kernel_size=stride, stride=stride)
            return pooled.reshape(b, hp, wp, self.output_dim).permute(0, 3, 1, 2).contiguous()
        flat = cat.permute(0, 2, 3, 1).reshape(b * hp * wp, 1, c_total)
        pooled = F.adaptive_avg_pool1d(flat.cpu(), self.output_dim).to(cat.device)
        return pooled.reshape(b, hp, wp, self.output_dim).permute(0, 3, 1, 2).contiguous()


def export_backbone_coreml(
    extractor: PatchFeatureExtractor,
    output_path: str | Path,
    image_size: int = 224,
    fp16: bool = True,
) -> Path:
    import coremltools as ct

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = extractor.to("cpu").eval()
    example = torch.zeros((1, 3, image_size, image_size), dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(cpu_model, example)

    precision = ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=example.shape, dtype=np.float32)],
        outputs=[ct.TensorType(name="features")],
        compute_precision=precision,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS13,
    )
    mlmodel.save(str(out))
    return out


class CoreMLFeatureExtractor:
    def __init__(self, mlpackage_path: str | Path) -> None:
        import coremltools as ct

        self.model = ct.models.MLModel(str(mlpackage_path))

    def __call__(self, batch_nchw: np.ndarray) -> np.ndarray:
        outputs = []
        for idx in range(batch_nchw.shape[0]):
            sample = np.ascontiguousarray(batch_nchw[idx : idx + 1], dtype=np.float32)
            pred = self.model.predict({"image": sample})
            outputs.append(np.asarray(pred["features"], dtype=np.float32))
        return np.concatenate(outputs, axis=0)
