from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.optim import Optimizer
from torch.utils.data import DataLoader, TensorDataset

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
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def extract_multiscale(self, x: torch.Tensor) -> list[torch.Tensor]:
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
        g = self.grid_size
        fused_maps: list[torch.Tensor] = []
        for group in self.fuse_groups:
            stacked = torch.stack([collected[i] for i in group], dim=0).mean(dim=0)
            fused_maps.append(stacked.transpose(1, 2).reshape(b, self.embed_dim, g, g).contiguous())
        return fused_maps


@dataclass(frozen=True)
class DinomalyConfig:
    backbone_name: str = "dinov2_vits14_reg"
    resize_size: int = 392
    image_size: int = 392
    center_crop: bool = False
    bottleneck_dropout: float = 0.2
    decoder_depth: int = 8
    num_heads: int = 6
    mlp_ratio: float = 4.0
    gaussian_sigma: float = 4.0
    score_top_frac: float = 0.01
    p_final: float = 0.9
    easy_weight: float = 0.1
    lr: float = 2e-3
    final_lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup_iters: int = 100
    seed: int = 42


class FP32LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.layer_norm(
            x.float(),
            self.normalized_shape,
            self.weight.float() if self.weight is not None else None,
            self.bias.float() if self.bias is not None else None,
            self.eps,
        )
        return out.to(x.dtype)


class BottleneckMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class LinearAttention2(nn.Module):
    def __init__(
        self, dim: int, num_heads: int = 6, qkv_bias: bool = True, eps: float = 1e-6
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = F.elu(qkv[0].float()) + 1.0
        k = F.elu(qkv[1].float()) + 1.0
        v = qkv[2].float()
        kv = torch.matmul(k.transpose(-2, -1), v)
        denom = torch.matmul(q, k.sum(dim=-2, keepdim=True).transpose(-2, -1)) + self.eps
        out = (torch.matmul(q, kv) / denom).transpose(1, 2).reshape(b, n, c).to(x.dtype)
        return self.proj(out)


class LinearViTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 6, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = FP32LayerNorm(dim, eps=1e-6)
        self.attn = LinearAttention2(dim=dim, num_heads=num_heads, qkv_bias=True, eps=1e-6)
        self.norm2 = FP32LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class StableAdamW(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 2e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        amsgrad: bool = True,
        clip_threshold: float = 1.0,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            clip_threshold=clip_threshold,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            wd = group["weight_decay"]
            amsgrad = group["amsgrad"]
            clip_threshold = group["clip_threshold"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    if amsgrad:
                        state["max_exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                state["step"] += 1
                step = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bias_c1 = 1.0 - beta1**step
                bias_c2 = 1.0 - beta2**step
                if amsgrad:
                    max_sq = state["max_exp_avg_sq"]
                    torch.maximum(max_sq, exp_avg_sq, out=max_sq)
                    denom = (max_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)
                else:
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)
                rms = torch.sqrt(torch.mean((grad / denom) ** 2)).clamp(min=clip_threshold)
                update = (exp_avg / denom) * (lr / (bias_c1 * rms))
                p_data = p.data.float()
                if wd != 0.0:
                    p_data.mul_(1.0 - lr * wd)
                p_data.sub_(update)
                p.data.copy_(p_data.to(p.dtype))
        return loss


class WarmCosineLR:
    def __init__(
        self,
        optimizer: Optimizer,
        base_lr: float,
        final_lr: float,
        total_iters: int,
        warmup_iters: int = 100,
    ) -> None:
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.final_lr = final_lr
        self.total_iters = max(1, total_iters)
        self.warmup_iters = min(warmup_iters, max(0, self.total_iters // 4))
        self.current_iter = 0

    def step(self) -> float:
        self.current_iter += 1
        it = self.current_iter
        if self.warmup_iters > 0 and it <= self.warmup_iters:
            lr = self.base_lr * (float(it) / float(self.warmup_iters))
        else:
            span = max(1, self.total_iters - self.warmup_iters)
            progress = min(1.0, float(it - self.warmup_iters) / float(span))
            lr = self.final_lr + 0.5 * (self.base_lr - self.final_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr


def hard_mining_cosine_loss(
    encoder_maps: list[torch.Tensor],
    decoder_maps: list[torch.Tensor],
    p: float = 0.9,
    easy_weight: float = 0.1,
) -> torch.Tensor:
    total_loss = torch.zeros((), dtype=torch.float32, device=encoder_maps[0].device)
    for en, de in zip(encoder_maps, decoder_maps, strict=True):
        en_n = F.normalize(en.float(), dim=1, eps=1e-6)
        de_n = F.normalize(de.float(), dim=1, eps=1e-6)
        flat = (1.0 - (en_n * de_n).sum(dim=1)).reshape(-1)
        if p > 0.0 and flat.numel() > 1:
            thresh = torch.quantile(flat.detach(), min(0.99, max(0.0, p)))
            weights = torch.where(flat.detach() >= thresh, 1.0, easy_weight)
            total_loss = total_loss + (flat * weights).mean()
        else:
            total_loss = total_loss + flat.mean()
    return total_loss / float(len(encoder_maps))


class DinomalyModel(nn.Module):
    def __init__(
        self,
        config: DinomalyConfig | None = None,
        pretrained: bool = True,
        device: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else DinomalyConfig()
        self.device_obj = resolve_torch_device(device)
        self.encoder = DINOv2FeatureExtractor(
            backbone_name=self.config.backbone_name,
            pretrained=pretrained,
            image_size=self.config.image_size,
        )
        dim = self.encoder.embed_dim
        self.grid_size = self.encoder.grid_size
        self.top_k = max(
            1, int(round(self.config.score_top_frac * self.grid_size * self.grid_size))
        )
        self.bottleneck = BottleneckMLP(
            dim=dim,
            hidden_dim=int(dim * self.config.mlp_ratio),
            drop=self.config.bottleneck_dropout,
        )
        self.decoder = nn.ModuleList(
            [
                LinearViTBlock(
                    dim=dim,
                    num_heads=self.config.num_heads,
                    mlp_ratio=self.config.mlp_ratio,
                )
                for _ in range(self.config.decoder_depth)
            ]
        )
        self._init_trainable_weights()
        self.to(self.device_obj)

    def _init_trainable_weights(self) -> None:
        for mod in [self.bottleneck, self.decoder]:
            for m in mod.modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def trainable_parameters(self):
        return list(self.bottleneck.parameters()) + list(self.decoder.parameters())

    def forward_decoder(self, en_low: torch.Tensor, en_high: torch.Tensor) -> list[torch.Tensor]:
        b, dim, g, _ = en_low.shape
        h = self.bottleneck((0.5 * (en_low + en_high)).reshape(b, dim, g * g).transpose(1, 2))
        dec_tokens: list[torch.Tensor] = []
        for blk in self.decoder:
            h = blk(h)
            dec_tokens.append(h)
        half = len(dec_tokens) // 2
        high_tok = torch.stack(dec_tokens[:half], dim=0).mean(dim=0)
        low_tok = torch.stack(dec_tokens[half:], dim=0).mean(dim=0)
        return [
            low_tok.transpose(1, 2).reshape(b, dim, g, g).contiguous(),
            high_tok.transpose(1, 2).reshape(b, dim, g, g).contiguous(),
        ]

    def forward_features(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        with torch.no_grad():
            en_maps = self.encoder.extract_multiscale(x)
        return en_maps, self.forward_decoder(en_maps[0], en_maps[1])

    def forward_anomaly_grid(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        en_maps, de_maps = self.forward_features(x)
        dists = []
        for en, de in zip(en_maps, de_maps, strict=True):
            en_n = F.normalize(en.float(), dim=1, eps=1e-6)
            de_n = F.normalize(de.float(), dim=1, eps=1e-6)
            dists.append(1.0 - (en_n * de_n).sum(dim=1))
        amap_grid = torch.stack(dists, dim=0).mean(dim=0)
        flat = amap_grid.reshape(x.shape[0], self.grid_size * self.grid_size)
        scores = torch.topk(flat, k=self.top_k, dim=1, largest=True, sorted=False).values.mean(
            dim=1
        )
        return scores, amap_grid

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_anomaly_grid(x)

    @torch.no_grad()
    def predict_tensors(
        self,
        batch_nchw: np.ndarray,
        batch_size: int = 16,
        compute_maps: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        self.eval()
        self.encoder.eval()
        total = batch_nchw.shape[0]
        all_scores: list[np.ndarray] = []
        all_grids: list[np.ndarray] = []
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            x = torch.from_numpy(batch_nchw[start:end]).to(self.device_obj)
            scores, grid = self.forward_anomaly_grid(x)
            all_scores.append(scores.detach().cpu().numpy().astype(np.float32))
            if compute_maps:
                all_grids.append(grid.detach().cpu().numpy().astype(np.float32))

        scores_np = np.concatenate(all_scores, axis=0)
        if not compute_maps:
            return scores_np, None

        grids_np = np.concatenate(all_grids, axis=0)
        target = self.config.image_size
        out_maps = np.empty((total, target, target), dtype=np.float32)
        for i in range(total):
            up = cv2.resize(grids_np[i], (target, target), interpolation=cv2.INTER_LINEAR)
            if self.config.gaussian_sigma > 0.0:
                up = gaussian_filter(up, sigma=self.config.gaussian_sigma).astype(np.float32)
            out_maps[i] = up
        return scores_np, out_maps

    def save(
        self,
        path: str | Path,
        step: int = 0,
        optimizer_state: dict | None = None,
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "config": asdict(self.config),
            "bottleneck": self.bottleneck.state_dict(),
            "decoder": self.decoder.state_dict(),
            "step": int(step),
        }
        if optimizer_state is not None:
            payload["optimizer"] = optimizer_state
        torch.save(payload, out)
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        pretrained: bool = True,
        device: str | None = None,
    ) -> DinomalyModel:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(config=DinomalyConfig(**ckpt["config"]), pretrained=pretrained, device=device)
        model.bottleneck.load_state_dict(ckpt["bottleneck"])
        model.decoder.load_state_dict(ckpt["decoder"])
        model.eval()
        return model


@torch.no_grad()
def _extract_cached_encoder_maps(
    model: DinomalyModel,
    train_nchw: np.ndarray,
    batch_size: int = 16,
    storage_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.encoder.eval()
    lows: list[torch.Tensor] = []
    highs: list[torch.Tensor] = []
    for start in range(0, int(train_nchw.shape[0]), batch_size):
        x = torch.from_numpy(train_nchw[start : start + batch_size]).to(model.device_obj)
        en_maps = model.encoder.extract_multiscale(x)
        lows.append(en_maps[0].detach().to("cpu", dtype=storage_dtype))
        highs.append(en_maps[1].detach().to("cpu", dtype=storage_dtype))
    return torch.cat(lows, dim=0), torch.cat(highs, dim=0)


def train_dinomaly(
    model: DinomalyModel,
    train_nchw: np.ndarray,
    total_iters: int,
    batch_size: int = 16,
    checkpoint_path: str | Path | None = None,
    save_every: int = 1000,
    log_every: int = 200,
    cache_encoder_features: bool = True,
    max_cache_gb: float = 12.0,
) -> dict[str, float]:
    torch.manual_seed(model.config.seed)
    np.random.seed(model.config.seed)

    n_samples = int(train_nchw.shape[0])
    eff_bs = max(1, min(batch_size, n_samples))
    est_bytes = n_samples * 2 * model.encoder.embed_dim * (model.grid_size**2) * 2
    use_cache = cache_encoder_features and (est_bytes <= int(max_cache_gb * (1 << 30)))
    if use_cache:
        cache_dtype = torch.float32 if n_samples <= 512 else torch.float16
        en_low_all, en_high_all = _extract_cached_encoder_maps(
            model, train_nchw, batch_size=eff_bs, storage_dtype=cache_dtype
        )
        ds: TensorDataset = TensorDataset(en_low_all, en_high_all)
    else:
        ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(train_nchw, dtype=np.float32)))

    loader = DataLoader(ds, batch_size=eff_bs, shuffle=True, drop_last=False)
    optimizer = StableAdamW(
        model.trainable_parameters(),
        lr=model.config.lr,
        weight_decay=model.config.weight_decay,
        amsgrad=True,
    )
    scheduler = WarmCosineLR(
        optimizer,
        base_lr=model.config.lr,
        final_lr=model.config.final_lr,
        total_iters=total_iters,
        warmup_iters=model.config.warmup_iters,
    )

    start_step = 0
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.bottleneck.load_state_dict(ckpt["bottleneck"])
        model.decoder.load_state_dict(ckpt["decoder"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        for _ in range(start_step):
            scheduler.step()

    use_cuda_bf16 = model.device_obj.type == "cuda" and torch.cuda.is_bf16_supported()
    p_warmup = max(1, min(1000, total_iters // 5))
    losses: list[float] = []
    step = start_step

    model.encoder.eval()
    model.bottleneck.train()
    model.decoder.train()

    data_iter = iter(loader)
    while step < total_iters:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        step += 1
        p_cur = min(model.config.p_final, model.config.p_final * (float(step) / float(p_warmup)))
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_bf16):
            if use_cache:
                en_maps = [
                    batch[0].to(model.device_obj, dtype=torch.float32, non_blocking=True),
                    batch[1].to(model.device_obj, dtype=torch.float32, non_blocking=True),
                ]
                de_maps = model.forward_decoder(en_maps[0], en_maps[1])
            else:
                en_maps, de_maps = model.forward_features(
                    batch[0].to(model.device_obj, non_blocking=True)
                )
            loss = hard_mining_cosine_loss(
                en_maps, de_maps, p=p_cur, easy_weight=model.config.easy_weight
            )

        loss.backward()
        nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=0.5)
        optimizer.step()
        lr_cur = scheduler.step()
        loss_val = float(loss.detach().cpu().item())
        losses.append(loss_val)

        if log_every > 0 and (step % log_every == 0 or step == total_iters):
            print(f"step={step}/{total_iters} loss={loss_val:.4f} p={p_cur:.2f} lr={lr_cur:.5f}")
        if checkpoint_path is not None and save_every > 0 and step % save_every == 0:
            model.save(checkpoint_path, step=step, optimizer_state=optimizer.state_dict())

    if checkpoint_path is not None:
        model.save(checkpoint_path, step=step, optimizer_state=optimizer.state_dict())

    model.eval()
    return {
        "steps": float(step),
        "final_loss": float(losses[-1]) if losses else 0.0,
        "mean_last_50_loss": float(np.mean(losses[-50:])) if losses else 0.0,
    }
