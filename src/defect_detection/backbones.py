from __future__ import annotations

import timm
import torch
import torch.nn as nn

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
