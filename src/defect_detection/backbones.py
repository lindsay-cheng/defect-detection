from __future__ import annotations

from dataclasses import dataclass

import timm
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
    kind: str
    output_dim: int
    default_resize: int
    default_image_size: int
    grid_size: int


BACKBONE_SPECS: dict[str, BackboneSpec] = {
    "dinov2_vits14_reg": BackboneSpec(
        name="dinov2_vits14_reg",
        kind="vit",
        output_dim=768,
        default_resize=448,
        default_image_size=392,
        grid_size=28,
    ),
    "wide_resnet50_2": BackboneSpec(
        name="wide_resnet50_2",
        kind="cnn",
        output_dim=1024,
        default_resize=256,
        default_image_size=224,
        grid_size=28,
    ),
    "resnet18": BackboneSpec(
        name="resnet18",
        kind="cnn",
        output_dim=384,
        default_resize=256,
        default_image_size=224,
        grid_size=28,
    ),
}

DINOV2_TIMM_NAMES: dict[str, str] = {
    "dinov2_vits14_reg": "vit_small_patch14_reg4_dinov2.lvd142m",
}


def resolve_torch_device(preferred: str | None = None) -> torch.device:
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CNNFeatureExtractor(nn.Module):
    def __init__(
        self,
        backbone_name: str = "wide_resnet50_2",
        pretrained: bool = True,
        patch_pool_size: int = 3,
        output_dim: int | None = None,
    ) -> None:
        super().__init__()
        if backbone_name not in ("wide_resnet50_2", "resnet18"):
            raise ValueError(f"Unsupported CNN backbone: {backbone_name}")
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


class DINOv2FeatureExtractor(nn.Module):
    def __init__(
        self,
        backbone_name: str = "dinov2_vits14_reg",
        pretrained: bool = True,
        image_size: int = 392,
        target_layers: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9),
        fuse_groups: tuple[tuple[int, ...], ...] = ((0, 1, 2, 3), (4, 5, 6, 7)),
    ) -> None:
        super().__init__()
        if backbone_name not in DINOV2_TIMM_NAMES:
            raise ValueError(f"Unsupported DINOv2 backbone: {backbone_name}")
        self.backbone_name = backbone_name
        self.image_size = image_size
        self.target_layers = target_layers
        self.fuse_groups = fuse_groups
        self.vit = timm.create_model(
            DINOV2_TIMM_NAMES[backbone_name],
            pretrained=pretrained,
            img_size=image_size,
            dynamic_img_size=False,
        )
        for blk in self.vit.blocks:
            if hasattr(blk, "attn") and hasattr(blk.attn, "fused_attn"):
                blk.attn.fused_attn = False
        self.num_prefix_tokens = int(self.vit.num_prefix_tokens)
        self.embed_dim = int(self.vit.embed_dim)
        self.grid_size = image_size // 14
        self.output_dim = self.embed_dim * len(fuse_groups)
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def extract_multiscale(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        toks = self.vit.patch_embed(x)
        toks = self.vit._pos_embed(toks)
        toks = self.vit.patch_drop(toks)
        toks = self.vit.norm_pre(toks)
        collected: list[torch.Tensor] = []
        max_layer = max(self.target_layers)
        target_set = set(self.target_layers)
        for idx, blk in enumerate(self.vit.blocks):
            toks = blk(toks)
            if idx in target_set:
                collected.append(toks[:, self.num_prefix_tokens :, :])
            if idx >= max_layer:
                break
        b = x.shape[0]
        h = self.grid_size
        w = self.grid_size
        fused_maps: list[torch.Tensor] = []
        for group in self.fuse_groups:
            stacked = torch.stack([collected[i] for i in group], dim=0).mean(dim=0)
            fmap = stacked.transpose(1, 2).reshape(b, self.embed_dim, h, w).contiguous()
            fused_maps.append(fmap)
        bottleneck_tokens = torch.stack(collected, dim=0).mean(dim=0)
        return fused_maps, bottleneck_tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused_maps, _ = self.extract_multiscale(x)
        return torch.cat(fused_maps, dim=1).contiguous()


def build_feature_extractor(
    backbone_name: str,
    pretrained: bool = True,
    image_size: int | None = None,
    patch_pool_size: int = 3,
    output_dim: int | None = None,
) -> nn.Module:
    if backbone_name not in BACKBONE_SPECS:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    spec = BACKBONE_SPECS[backbone_name]
    if spec.kind == "vit":
        return DINOv2FeatureExtractor(
            backbone_name=backbone_name,
            pretrained=pretrained,
            image_size=image_size if image_size is not None else spec.default_image_size,
        )
    return CNNFeatureExtractor(
        backbone_name=backbone_name,
        pretrained=pretrained,
        patch_pool_size=patch_pool_size,
        output_dim=output_dim,
    )
