"""Continuous multimodal FTMT fusion, reliability gating and task heads.

The independent modality benchmarks remain outside this module. This model
consumes their temporal feature sequences and follows the continuous fusion
diagram in order: alignment/projection, temporal attention, modality attention,
quality-aware reliability weighting, then action and boundary heads.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


FUSION_VARIANTS = {
    # Paper stages A-D. Stage A keeps embeddings and all non-attention
    # settings identical; Stage C/D use self-attention unless overridden.
    "A0": dict(fusion_method="sum", temporal_attention=False,
               modality_attention=False),
    "A1": dict(fusion_method="sum", temporal_attention=True,
               modality_attention=False),
    "A2": dict(fusion_method="sum", temporal_attention=False,
               modality_attention=True),
    "A3": dict(fusion_method="sum", temporal_attention=True,
               modality_attention=True),
    "T0": dict(fusion_method="sum", temporal_operator="self"),
    "T1": dict(fusion_method="sum", temporal_operator="causal"),
    "T2": dict(fusion_method="sum", temporal_operator="local"),
    "T3": dict(fusion_method="sum", temporal_operator="conv"),
    "M0": dict(fusion_method="sum", modality_operator="self"),
    "M1": dict(fusion_method="sum", modality_operator="cross"),
    "M2": dict(fusion_method="sum", modality_operator="gate"),
    "F0": dict(fusion_method="concat"),
    "F1": dict(fusion_method="sum"),
    "F2": dict(fusion_method="fixed"),
    "F3": dict(fusion_method="global"),
    "F4": dict(fusion_method="learned", quality_dim=0),
    "F5": dict(fusion_method="quality_gate"),
    "R0": dict(fusion_method="quality_gate", residual_mode="none"),
    "R1": dict(fusion_method="quality_gate", residual_mode="mean_fixed"),
    "R2": dict(fusion_method="quality_gate", residual_mode="mean_learnable"),
    # Main feature-level comparisons.
    "C1": dict(fusion_method="concat", temporal_attention=False,
               modality_attention=False, use_modality_embedding=False,
               use_time_embedding=False),
    "C2": dict(fusion_method="sum", temporal_attention=False,
               modality_attention=False, use_modality_embedding=False,
               use_time_embedding=False),
    "C3": dict(fusion_method="fixed", temporal_attention=False,
               modality_attention=False, use_modality_embedding=False,
               use_time_embedding=False),
    "C4": dict(fusion_method="global", temporal_attention=False,
               modality_attention=False, use_modality_embedding=False,
               use_time_embedding=False),
    "C5": dict(fusion_method="sum", temporal_attention=True,
               modality_attention=False),
    "C6": dict(fusion_method="sum", temporal_attention=False,
               modality_attention=True),
    "C7": dict(fusion_method="sum"),
    "C7-MD": dict(fusion_method="sum"),
    # Reliability and residual progression.
    "D1": dict(fusion_method="sum"),
    "D2": dict(fusion_method="fixed"),
    "D3": dict(fusion_method="learned"),
    "D4": dict(fusion_method="quality_gate"),
    "D5": dict(fusion_method="sum", residual_mode="mean_fixed"),
    "D6": dict(fusion_method="quality_gate", residual_mode="mean_fixed"),
    "D7": dict(fusion_method="quality_gate", residual_mode="mean_learnable"),
    "E1": dict(fusion_method="quality_gate", residual_mode="mean_learnable"),
    # One-factor-at-a-time ablations around D7.
    "E2": dict(fusion_method="quality_gate", residual_mode="mean_learnable",
               temporal_attention=False),
    "E3": dict(fusion_method="quality_gate", residual_mode="mean_learnable",
               modality_attention=False),
    "E4": dict(fusion_method="sum", residual_mode="mean_learnable"),
    "E5": dict(fusion_method="learned", residual_mode="mean_learnable",
               quality_dim=0),
    "E6": dict(fusion_method="quality_gate"),
    "E7": dict(fusion_method="quality_gate", residual_mode="mean_fixed"),
    "E8": dict(fusion_method="quality_gate", residual_mode="mean_learnable",
               use_auxiliary=False),
    "E9": dict(fusion_method="quality_gate", residual_mode="mean_learnable",
               use_modality_embedding=False),
    "E10": dict(fusion_method="quality_gate", residual_mode="mean_learnable",
                use_time_embedding=False),
    # Optional robustness/supervision variants; their objective/augmentation
    # is selected by the benchmark runner rather than changing the fusion graph.
    "X1": dict(fusion_method="quality_gate", residual_mode="mean_learnable"),
    "X2": dict(fusion_method="quality_gate", residual_mode="mean_learnable"),
    "X3": dict(fusion_method="quality_gate", residual_mode="mean_learnable"),
    "X4": dict(fusion_method="quality_gate", residual_mode="mean_learnable"),
    "X5": dict(fusion_method="quality_gate", residual_mode="mean_learnable"),
}


class TemporalFeatureAlignment(nn.Module):
    """Align one modality's (B,T,Dm) sequence to K tokens of width D."""

    def __init__(self, input_dim: int, d_model: int, tokens: int, dropout: float):
        super().__init__()
        self.tokens = tokens
        self.projection = nn.Sequential(
            nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError(f"Expected temporal features (B,T,D), got {tuple(features.shape)}")
        aligned = F.adaptive_avg_pool1d(features.transpose(1, 2), self.tokens)
        return self.projection(aligned.transpose(1, 2))


class FTMTLayer(nn.Module):
    """Factorized temporal and modality operators, in sequence."""

    def __init__(self, d_model: int, heads: int, dropout: float, feedforward: int,
                 temporal_attention: bool = True,
                 modality_attention: bool = True,
                 temporal_operator: str = "self",
                 modality_operator: str = "self"):
        super().__init__()
        if temporal_operator not in {"self", "causal", "local", "conv"}:
            raise ValueError(f"Unknown temporal operator: {temporal_operator}")
        if modality_operator not in {"self", "cross", "gate"}:
            raise ValueError(f"Unknown modality operator: {modality_operator}")
        self.temporal_operator = temporal_operator
        self.modality_operator = modality_operator
        self.temporal_attention = (
            nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
            if temporal_operator != "conv" else None
        )
        self.temporal_conv = (
            nn.Conv1d(d_model, d_model, kernel_size=3)
            if temporal_operator == "conv" else None
        )
        self.modality_attention = (
            nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
            if modality_operator != "gate" else None
        )
        self.modality_gate = (
            nn.Linear(d_model, 1) if modality_operator == "gate" else None
        )
        self.temporal_norm1 = nn.LayerNorm(d_model)
        self.temporal_norm2 = nn.LayerNorm(d_model)
        self.modality_norm1 = nn.LayerNorm(d_model)
        self.modality_norm2 = nn.LayerNorm(d_model)
        self.temporal_ffn = self._ffn(d_model, feedforward, dropout)
        self.modality_ffn = self._ffn(d_model, feedforward, dropout)
        self.use_temporal_attention = temporal_attention
        self.use_modality_attention = modality_attention

    @staticmethod
    def _ffn(width: int, hidden: int, dropout: float) -> nn.Module:
        return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout),
                             nn.Linear(hidden, width), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, return_attention: bool = False,
                modality_mask: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # x: B,M,K,D; temporal attention does not mix modality streams.
        # modality_mask: optional (B,M) bool, True = modality observed. Missing
        # modalities are excluded as keys/values of the modality operator.
        batch, modalities, tokens, width = x.shape
        temporal = x.reshape(batch * modalities, tokens, width)
        if self.use_temporal_attention:
            if self.temporal_operator == "conv":
                temporal_out = self.temporal_conv(
                    F.pad(temporal.transpose(1, 2), (2, 0))
                ).transpose(1, 2)
                temporal_map = (
                    temporal.new_zeros(batch * modalities, tokens, tokens)
                    if return_attention else None
                )
            else:
                if self.temporal_attention is None:
                    raise RuntimeError("Temporal attention module was not initialized")
                attn_mask = None
                if self.temporal_operator == "causal":
                    attn_mask = torch.ones(
                        tokens, tokens, dtype=torch.bool, device=temporal.device
                    ).triu(diagonal=1)
                elif self.temporal_operator == "local":
                    positions = torch.arange(tokens, device=temporal.device)
                    attn_mask = (positions[:, None] - positions[None, :]).abs() > 1
                temporal_out, temporal_map = self.temporal_attention(
                    temporal, temporal, temporal, attn_mask=attn_mask,
                    need_weights=return_attention
                )
        else:
            temporal_out = torch.zeros_like(temporal)
            temporal_map = (temporal.new_zeros(batch * modalities, tokens, tokens)
                            if return_attention else None)
        temporal = self.temporal_norm1(temporal + temporal_out)
        temporal = self.temporal_norm2(temporal + self.temporal_ffn(temporal))
        x = temporal.reshape(batch, modalities, tokens, width)

        # Each aligned time bin mixes information across the modality axis.
        cross_modal = x.permute(0, 2, 1, 3).reshape(batch * tokens, modalities, width)
        if self.use_modality_attention:
            if self.modality_operator == "gate":
                if self.modality_gate is None:
                    raise RuntimeError("Modality gate was not initialized")
                modal_weights = self.modality_gate(cross_modal).softmax(dim=1)
                modal_out = cross_modal * modal_weights * modalities
                modal_map = (
                    modal_weights.transpose(1, 2).expand(-1, modalities, -1)
                    if return_attention else None
                )
            else:
                if self.modality_attention is None:
                    raise RuntimeError("Modality attention module was not initialized")
                attn_mask = (
                    torch.eye(modalities, dtype=torch.bool, device=cross_modal.device)
                    if self.modality_operator == "cross" else None
                )
                if modality_mask is not None:
                    # (B*K, M, M) boolean mask: block keys of missing modalities.
                    key_missing = (~modality_mask).repeat_interleave(tokens, dim=0)
                    full = key_missing[:, None, :].expand(-1, modalities, -1)
                    if attn_mask is not None:
                        full = full | attn_mask[None]
                    # Queries with no valid key get a zero update instead of NaN.
                    no_key = full.all(dim=-1)
                    full = full & ~no_key[..., None]
                    attn_mask = full.repeat_interleave(
                        self.modality_attention.num_heads, dim=0)
                    modal_out, modal_map = self.modality_attention(
                        cross_modal, cross_modal, cross_modal, attn_mask=attn_mask,
                        need_weights=return_attention
                    )
                    modal_out = modal_out.masked_fill(no_key[..., None], 0.0)
                else:
                    modal_out, modal_map = self.modality_attention(
                        cross_modal, cross_modal, cross_modal, attn_mask=attn_mask,
                        need_weights=return_attention
                    )
        else:
            modal_out = torch.zeros_like(cross_modal)
            modal_map = (cross_modal.new_zeros(batch * tokens, modalities, modalities)
                         if return_attention else None)
        cross_modal = self.modality_norm1(cross_modal + modal_out)
        cross_modal = self.modality_norm2(cross_modal + self.modality_ffn(cross_modal))
        x = cross_modal.reshape(batch, tokens, modalities, width).permute(0, 2, 1, 3)
        maps = {}
        if return_attention:
            maps = {
                "temporal": temporal_map.reshape(batch, modalities, tokens, tokens),
                "modality": modal_map.reshape(batch, tokens, modalities, modalities),
            }
        return x, maps


class ReliabilityAwareHierarchicalFusion(nn.Module):
    """FTMT-Seq followed by quality-aware weighted-sum fusion and task heads."""

    MODALITIES = ("rgb", "skeleton", "imu")

    def __init__(self, input_dims: dict[str, int], num_classes: int = 35,
                 d_model: int = 256, tokens: int = 8, heads: int = 4,
                 depth: int = 2, quality_dim: int = 2, dropout: float = 0.1,
                 boundary_head: bool = False, residual_fusion: bool = False,
                 contrastive_dim: int = 128,
                 fusion_method: str = "quality_gate",
                 residual_mode: str = "none",
                 temporal_attention: bool = True,
                 modality_attention: bool = True,
                 use_modality_embedding: bool = True,
                 use_time_embedding: bool = True,
                 use_auxiliary: bool = True,
                 fixed_weights: tuple[float, ...] | None = None,
                 temporal_operator: str = "self",
                 modality_operator: str = "self",
                 modalities: tuple[str, ...] | None = None):
        super().__init__()
        self.modalities = self.MODALITIES if modalities is None else tuple(modalities)
        if not self.modalities or len(set(self.modalities)) != len(self.modalities):
            raise ValueError("modalities must contain unique modality names")
        unknown = set(self.modalities) - set(self.MODALITIES)
        if unknown:
            raise ValueError(f"Unknown modalities: {sorted(unknown)}")
        missing = set(self.modalities) - set(input_dims)
        if missing:
            raise ValueError(f"Missing feature dimensions: {sorted(missing)}")
        if depth < 1 or tokens < 1:
            raise ValueError("FTMT depth and token count must be positive")
        modality_count = len(self.modalities)
        self.tokens, self.quality_dim = tokens, quality_dim
        if residual_fusion and residual_mode == "none":
            residual_mode = "mean_learnable"
        if residual_mode not in {"none", "mean_fixed", "mean_learnable"}:
            raise ValueError(f"Unknown residual mode: {residual_mode}")
        if fusion_method not in {"concat", "sum", "fixed", "global", "learned", "quality_gate"}:
            raise ValueError(f"Unknown fusion method: {fusion_method}")
        self.fusion_method = fusion_method
        self.residual_mode = residual_mode
        self.residual_fusion = residual_mode != "none"
        self.use_modality_embedding = use_modality_embedding
        self.use_time_embedding = use_time_embedding
        self.use_auxiliary = use_auxiliary
        self.alignment = nn.ModuleDict({
            name: TemporalFeatureAlignment(input_dims[name], d_model, tokens, dropout)
            for name in self.modalities
        })
        self.time_embedding = nn.Parameter(torch.zeros(1, 1, tokens, d_model))
        self.modality_embedding = nn.Parameter(
            torch.zeros(1, modality_count, 1, d_model)
        )
        nn.init.trunc_normal_(self.time_embedding, std=0.02)
        nn.init.trunc_normal_(self.modality_embedding, std=0.02)
        self.ftmt = nn.ModuleList([
            FTMTLayer(d_model, heads, dropout, d_model * 2,
                      temporal_attention, modality_attention,
                      temporal_operator, modality_operator) for _ in range(depth)
        ])

        # The estimator scores observed quality; the gate maps feature + score
        # to a normalized modality weight for each aligned token.
        self.quality_estimators = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(quality_dim, 16), nn.GELU(), nn.Linear(16, 1))
            for name in self.modalities
        }) if quality_dim and fusion_method == "quality_gate" else nn.ModuleDict()
        gate_extra = 1 if fusion_method == "quality_gate" else 0
        self.reliability_gate = nn.Sequential(
            nn.Linear(d_model + gate_extra, d_model // 2),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model // 2, 1)
        ) if fusion_method in {"learned", "quality_gate"} else None
        if fixed_weights is None:
            fixed_weights = (1 / modality_count,) * modality_count
        weights = torch.as_tensor(fixed_weights, dtype=torch.float32)
        if (weights.numel() != modality_count or torch.any(weights < 0)
                or weights.sum() <= 0):
            raise ValueError(
                f"fixed_weights must contain {modality_count} nonnegative values "
                "with positive sum"
            )
        self.register_buffer("fixed_weights", weights / weights.sum())
        self.global_weights = (
            nn.Parameter(torch.zeros(modality_count))
            if fusion_method == "global" else None
        )
        self.action_head = nn.Linear(d_model, num_classes)
        self.boundary_head = nn.Linear(d_model, 2) if boundary_head else None

        # Auxiliary branches attach to raw backbone temporal features.
        self.auxiliary_heads = nn.ModuleDict({
            name: nn.Linear(input_dims[name], num_classes) for name in self.modalities
        })
        self.contrastive_heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(input_dims[name], d_model), nn.GELU(),
                                nn.Linear(d_model, contrastive_dim))
            for name in self.modalities
        })
        if residual_mode == "mean_learnable":
            self.residual_scale = nn.Parameter(torch.ones(()))
        elif residual_mode == "mean_fixed":
            self.register_buffer("residual_scale", torch.ones(()))
        if fusion_method == "concat":
            self.concat_projection = nn.Sequential(
                nn.Linear(modality_count * d_model, d_model),
                nn.LayerNorm(d_model), nn.GELU()
            )
        if not use_auxiliary:
            self.auxiliary_heads = nn.ModuleDict()

    def _quality_for_tokens(self, name: str, value: torch.Tensor,
                            reference: torch.Tensor) -> torch.Tensor:
        if not self.quality_dim:
            return reference.new_zeros(*reference.shape[:2], 0)
        if value is None:
            value = reference.new_zeros(*reference.shape[:2], self.quality_dim)
        if value.ndim != 3 or value.shape[-1] != self.quality_dim:
            raise ValueError(f"{name} quality must have shape (B,T,{self.quality_dim})")
        value = F.adaptive_avg_pool1d(value.transpose(1, 2), self.tokens).transpose(1, 2)
        return value

    def forward(self, features: dict[str, torch.Tensor],
                quality: dict[str, torch.Tensor] | None = None,
                return_attention: bool = False,
                modality_mask: torch.Tensor | None = None) -> dict[str, object]:
        """modality_mask: optional (B,M) bool in ``self.modalities`` order;
        True = observed. Missing modalities are excluded from modality
        attention and from the fusion weights (mask-aware fusion)."""
        absent = set(self.modalities) - set(features)
        if absent:
            raise ValueError(f"Missing feature sequences: {sorted(absent)}")
        projected = torch.stack([self.alignment[name](features[name])
                                 for name in self.modalities], dim=1)
        x = projected
        if self.use_time_embedding:
            x = x + self.time_embedding
        if self.use_modality_embedding:
            x = x + self.modality_embedding
        attention_maps = []
        for layer in self.ftmt:
            x, maps = layer(x, return_attention=return_attention,
                            modality_mask=modality_mask)
            if return_attention:
                attention_maps.append(maps)

        quality_scores = []
        for name in self.modalities:
            if self.quality_dim and name in self.quality_estimators:
                q = self._quality_for_tokens(
                    name, None if quality is None else quality.get(name), x[:, 0]
                )
                quality_scores.append(self.quality_estimators[name](q).squeeze(-1))
            else:
                quality_scores.append(x.new_zeros(x.shape[0], self.tokens))
        quality_score_tensor = torch.stack(quality_scores, dim=-1)
        modality_count = len(self.modalities)

        if modality_mask is not None:
            present = modality_mask.to(x.dtype).view(x.shape[0], modality_count, 1, 1)
            x = x * present
        if self.fusion_method == "concat":
            fused = self.concat_projection(x.permute(0, 2, 1, 3).flatten(2))
            modality_weights = x.new_full(
                (x.shape[0], self.tokens, modality_count), 1 / modality_count
            )
        elif self.fusion_method == "sum":
            fused = x.sum(dim=1)
            if modality_mask is not None:
                count = modality_mask.sum(dim=1).clamp_min(1).to(x.dtype)
                fused = fused * (modality_count / count).view(-1, 1, 1)
            modality_weights = x.new_full(
                (x.shape[0], self.tokens, modality_count), 1 / modality_count
            )
        elif self.fusion_method in {"fixed", "global"}:
            base = (self.fixed_weights if self.fusion_method == "fixed"
                    else self.global_weights.softmax(dim=0))
            modality_weights = base.view(1, 1, modality_count).expand(
                x.shape[0], self.tokens, modality_count
            )
            if modality_mask is not None:
                modality_weights = modality_weights * modality_mask[:, None, :].to(x.dtype)
                modality_weights = modality_weights / modality_weights.sum(
                    dim=-1, keepdim=True).clamp_min(1e-8)
            fused = (modality_weights.transpose(1, 2).unsqueeze(-1) * x).sum(dim=1)
        else:
            gate_inputs = []
            for index, name in enumerate(self.modalities):
                h = x[:, index]
                if self.fusion_method == "quality_gate":
                    gate_inputs.append(torch.cat((h, quality_score_tensor[..., index:index + 1]),
                                                 dim=-1))
                else:
                    gate_inputs.append(h)
            gate_logits = torch.stack([
                self.reliability_gate(g).squeeze(-1) for g in gate_inputs
            ], dim=1)
            if modality_mask is not None:
                gate_logits = gate_logits.masked_fill(
                    ~modality_mask[:, :, None], torch.finfo(gate_logits.dtype).min)
            modality_weights = gate_logits.softmax(dim=1).transpose(1, 2)
            fused = (modality_weights.transpose(1, 2).unsqueeze(-1) * x).sum(dim=1)
        if self.residual_mode != "none":
            if modality_mask is not None:
                count = modality_mask.sum(dim=1).clamp_min(1).to(x.dtype)
                mean = x.sum(dim=1) / count.view(-1, 1, 1)
            else:
                mean = x.mean(dim=1)
            fused = fused + self.residual_scale * mean

        output: dict[str, object] = {
            "action_logits": self.action_head(fused),
            "modality_weights": modality_weights,
            "quality_scores": quality_score_tensor,
            "fused_features": fused,
            "attention_maps": attention_maps,
        }
        if self.training:
            output["auxiliary_logits"] = {
                name: self.auxiliary_heads[name](features[name].mean(dim=1))
                for name in self.auxiliary_heads
            }
            output["contrastive_embeddings"] = {
                name: F.normalize(self.contrastive_heads[name](features[name].mean(dim=1)),
                                  dim=-1)
                for name in self.modalities
            }
        if self.boundary_head is not None:
            output["boundary_logits"] = self.boundary_head(fused)
        return output
