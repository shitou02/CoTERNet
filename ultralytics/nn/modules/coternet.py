# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Context-enhanced RGB reference construction (CRR) and joint CLT/ESR interaction."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.utils.ops import make_divisible

from .block import C2f
from .conv import Conv, DWConv


class RGBDSplit(nn.Module):
    """Expose aligned RGB and depth inputs as two explicit YAML branches."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split a four-channel RGB-D tensor without learning hidden stem parameters."""
        if x.shape[1] != 4:
            raise ValueError(f"RGBDSplit expects four input channels, got {x.shape[1]}")
        return x[:, :3], x[:, 3:4]


class ContextEnhancedRGBReference(nn.Module):
    """Enhance RGB with local CNN context and low-resolution token mixing."""

    def __init__(self, channels: int, pool_size: int = 8):
        """Initialize a CNN-transformer hybrid on the appearance stream."""
        super().__init__()
        token_channels = max(make_divisible(channels // 4, 8), 32)
        self.local = C2f(channels, channels, n=1, shortcut=True, e=0.25)
        self.pool_size = pool_size
        self.token_in = Conv(channels, token_channels, 1)
        self.norm = nn.LayerNorm(token_channels)
        self.attn = nn.MultiheadAttention(token_channels, 4, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(token_channels),
            nn.Linear(token_channels, token_channels * 2),
            nn.GELU(),
            nn.Linear(token_channels * 2, token_channels),
        )
        self.token_out = Conv(token_channels, channels, 1)
        gate_channels = max(channels // 8, 16)
        self.gate = nn.Sequential(Conv(channels * 2, gate_channels, 1), nn.Conv2d(gate_channels, 1, 1), nn.Sigmoid())

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Gate the context at each spatial location to construct the shared RGB reference."""
        local = self.local(rgb)
        pooled = F.adaptive_avg_pool2d(self.token_in(local), (self.pool_size, self.pool_size))
        tokens = pooled.flatten(2).transpose(1, 2)
        query, key, value = self.norm(tokens), self.norm(tokens), self.norm(tokens)
        tokens = tokens + self.attn(query, key, value, need_weights=False)[0]
        tokens = tokens + self.ffn(tokens)
        context = tokens.transpose(1, 2).reshape_as(pooled)
        context = self.token_out(F.interpolate(context, size=local.shape[-2:], mode="bilinear", align_corners=False))
        gate = self.gate(torch.cat((local, context), 1))
        return local + gate * context


class SelectiveCrossModalInteraction(nn.Module):
    """Use local correspondence for transport and spatial routing of local and global candidates."""

    offsets = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
    _legacy_modes = {
        "local": "clt_only",
        "global_reject": "esr_only",
        "ordinary": "direct_local",
        "scalar_gate": "image_level",
        "aligned_similarity": "preset",
    }
    variant = None
    mode = "full"
    return_evidence = False

    def __init__(
        self,
        channels: list[int] | tuple[int, int],
        pool_size: int = 8,
        return_evidence: bool = False,
        mode: str = "full",
    ):
        """Initialize neighborhood transport, pooled cross-attention, and evidence-conditioned routing."""
        super().__init__()
        mode = self._legacy_modes.get(mode, mode)
        supported_modes = {"full", "clt_only", "esr_only", "direct_local", "image_level", "preset"}
        if mode not in supported_modes:
            raise ValueError(f"Unsupported SelectiveCrossModalInteraction mode: {mode}")
        rgb_channels, depth_channels = channels
        embedding_dim = max(make_divisible(min(rgb_channels, depth_channels) // 2, 8), 32)
        self.pool_size = pool_size
        self.return_evidence = return_evidence
        self.mode = mode
        self.query = Conv(rgb_channels, embedding_dim, 1)
        self.key = Conv(depth_channels, embedding_dim, 1)
        self.local_value = Conv(depth_channels, rgb_channels, 1)
        self.local_refine = nn.Sequential(
            DWConv(rgb_channels, rgb_channels, 3), nn.Conv2d(rgb_channels, rgb_channels, 1)
        )
        self.rgb_token = Conv(rgb_channels, embedding_dim, 1)
        self.depth_token = Conv(depth_channels, embedding_dim, 1)
        self.rgb_norm = nn.LayerNorm(embedding_dim)
        self.depth_norm = nn.LayerNorm(embedding_dim)
        self.global_attn = nn.MultiheadAttention(embedding_dim, 4, batch_first=True)
        self.global_out = Conv(embedding_dim, rgb_channels, 1, act=False)
        route_channels = max(embedding_dim // 2, 16)
        self.router = nn.Sequential(Conv(4, route_channels, 3), nn.Conv2d(route_channels, 3, 1))
        self.scale = nn.Parameter(torch.tensor(-2.0))
        if self.variant == "decoupled":
            self.route_query = Conv(rgb_channels, embedding_dim, 1)
            self.route_key = Conv(depth_channels, embedding_dim, 1)

    @staticmethod
    def _shift(x: torch.Tensor, offset: tuple[int, int]) -> torch.Tensor:
        """Shift a feature map by at most one cell without circular wraparound."""
        dy, dx = offset
        height, width = x.shape[-2:]
        padded = F.pad(x, (1, 1, 1, 1))
        return padded[..., 1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]

    def _correspondence(self, query: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute one cosine score and one transport weight per offset."""
        query = F.normalize(query, dim=1)
        key = F.normalize(key, dim=1)
        scores = torch.stack([(query * self._shift(key, offset)).sum(1) for offset in self.offsets], 1)
        return scores, scores.softmax(1)

    def _local_candidate(self, reference: torch.Tensor, depth: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        values = self.local_value(depth)
        if self.variant == "uniform":
            message = sum(self._shift(values, offset) for offset in self.offsets) / len(self.offsets)
        else:
            message = sum(
                weights[:, i : i + 1] * self._shift(values, offset) for i, offset in enumerate(self.offsets)
            )
        return self.local_refine(reference + message)

    def _global_candidate(self, reference: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        grid = (self.pool_size, self.pool_size)
        rgb_map = F.adaptive_avg_pool2d(self.rgb_token(reference), grid)
        depth_map = F.adaptive_avg_pool2d(self.depth_token(depth), grid)
        rgb_tokens = self.rgb_norm(rgb_map.flatten(2).transpose(1, 2))
        depth_tokens = self.depth_norm(depth_map.flatten(2).transpose(1, 2))
        tokens = self.global_attn(rgb_tokens, depth_tokens, depth_tokens, need_weights=False)[0]
        context = tokens.transpose(1, 2).reshape_as(rgb_map)
        return self.global_out(F.interpolate(context, size=reference.shape[-2:], mode="bilinear", align_corners=False))

    @staticmethod
    def _relative_depth_gradient(depth: torch.Tensor) -> torch.Tensor:
        mean_depth = depth.mean(1, keepdim=True)
        gx = F.pad(mean_depth[..., 1:] - mean_depth[..., :-1], (0, 1, 0, 0))
        gy = F.pad(mean_depth[..., 1:, :] - mean_depth[..., :-1, :], (0, 0, 0, 1))
        magnitude = (gx.square() + gy.square() + 1e-6).sqrt()
        return (magnitude / magnitude.mean((2, 3), keepdim=True).clamp_min(1e-3)).tanh()

    def _routing_logits(
        self, depth: torch.Tensor, scores: torch.Tensor, weights: torch.Tensor, mode: str
    ) -> torch.Tensor:
        entropy = -(weights.clamp_min(1e-6).log() * weights).sum(1, keepdim=True) / math.log(len(self.offsets))
        center_margin = scores[:, :1] - scores[:, 1:].mean(1, keepdim=True)
        depth_gradient = self._relative_depth_gradient(depth)
        peak = weights.max(1, keepdim=True).values
        evidence = torch.cat((peak, 1 - entropy, center_margin.tanh(), depth_gradient), 1)
        logits = self.router(evidence)
        if mode == "image_level":
            return logits.mean((2, 3), keepdim=True).expand_as(logits)
        if mode == "preset":
            local_weight = center_margin.sigmoid()
            prior = torch.cat((local_weight, torch.zeros_like(local_weight), 1 - local_weight), 1)
            return prior.clamp_min(1e-6).log()
        return logits

    def forward(self, state: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]):
        """Transport local depth features and condition the residual update on spatial evidence."""
        reference, depth = state
        mode = self._legacy_modes.get(self.mode, self.mode)
        scores, transport_weights = self._correspondence(self.query(reference), self.key(depth))
        if self.variant == "decoupled":
            scores, routing_weights = self._correspondence(self.route_query(reference), self.route_key(depth))
        else:
            routing_weights = transport_weights

        if mode != "esr_only":
            local_candidate = self._local_candidate(reference, depth, transport_weights)
            if mode in {"clt_only", "direct_local"}:
                fused = reference + self.scale.sigmoid() * local_candidate
                if self.return_evidence:
                    ones = torch.ones_like(scores[:, :1])
                    return fused, torch.cat((ones, torch.zeros_like(ones), torch.zeros_like(ones)), 1)
                return fused

        global_candidate = self._global_candidate(reference, depth)
        logits = self._routing_logits(depth, scores, routing_weights, mode)
        if mode == "esr_only":
            global_weight, suppression_weight = logits[:, 1:].softmax(1).chunk(2, 1)
            local_weight = torch.zeros_like(global_weight)
            mixture = global_weight * global_candidate
        else:
            local_weight, global_weight, suppression_weight = logits.softmax(1).chunk(3, 1)
            mixture = local_weight * local_candidate + global_weight * global_candidate
        update = mixture * (1 - suppression_weight)
        fused = reference + self.scale.sigmoid() * update
        if self.return_evidence:
            return fused, torch.cat((local_weight, global_weight, suppression_weight), 1)
        return fused


class UniformNeighborhoodTransport(SelectiveCrossModalInteraction):
    """E1: keep original correspondence-derived routing but uniformly transport values."""

    variant = "uniform"


class DecoupledCorrespondenceRouting(SelectiveCrossModalInteraction):
    """E2: independent learned correspondence projections for routing and transport."""

    variant = "decoupled"
