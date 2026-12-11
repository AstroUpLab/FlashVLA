"""Event-Augmented Flow-Matching Vision-Language-Action (EventFlowVLA v2) Policy.

V2 Architectural Upgrades (shared fairly across ALL 5 controlled variants):
  1. High-resolution 14x14 spatial grid (NO destructive 6x6 avg-pooling!) combining pretrained
     SigLIP 14x14 semantic patches + lightweight FineRGBStem (0.4M) for exact color/fingertip
     localization, and spatially-aligned 14x14 EventVoxelEncoder.
  2. Language-Guided Spatial Keypoint Binding (CoordConv + Language-FiLM + 32 Differentiable
     Spatial Soft-Argmax Keypoints) -> sub-patch (< 5 mm) object & motion localization.
  3. Current-EE-Relative Action Chunks: predicts [x_cmd - ee_x, y_cmd - ee_y, z_cmd - ee_z, grip]
     over H=16 steps, eliminating global workspace coordinate drift.
  4. Ours-B (rgb_event_expert): Slow RGB-VLM pathway produces Language-Guided Spatial Attention
     Maps A_lang (cacheable for async dual-frequency control!), which directly route & pool the
     fast 14x14 Event motion map at the target object's location before injecting into the
     Action Expert's dedicated Event Cross-Attention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPModel, SiglipModel

from .event_encoder import (
    EVLAEventAdapter,
    EventVoxelEncoder,
    FineRGBStem,
    LanguageSpatialBinder,
    OpticalFlowEncoder,
    ReliabilityGatedFusion,
    _make_coord_grid,
    compute_rgb_quality_map,
    compute_wiener_reliability,
)

VALID_MODES = (
    "rgb_only",
    "rgb_history",
    "rgb_flow",          # C1: PUMA-style (ECCV 2026) RGB + Dense Optical Flow baseline
    "event_only",
    "evla_adapter",      # C2: E-VLA-style (ECCV 2026) Sync 25Hz Event-Frame Adapter baseline
    "rgb_event_vlm",
    "rgb_event_expert",
    "rgb_event_gated",
)


@dataclass
class EventVLAConfig:
    mode: str = "rgb_event_expert"
    backbone_name: str = "google/siglip-base-patch16-224"
    freeze_vision: bool = True
    unfreeze_last_vision_layers: int = 2
    freeze_text: bool = True
    d_model: int = 384
    n_heads: int = 6
    n_expert_layers: int = 4
    action_dim: int = 4
    state_dim: int = 4
    chunk_size: int = 16
    event_channels: int = 10
    spatial_size: int = 14
    num_keypoints: int = 32
    rgb_history_len: int = 3
    rgb_history_stride: int = 1
    flow_steps: int = 10
    dropout: float = 0.05
    use_relative_actions: bool = False
    state_dropout_prob: float = 0.50
    state_noise_std: float = 0.025
    # ICML 2027 principled reliability gate & systematic ablation switches
    # (defaults preserve 100% backward compatibility with legacy checkpoints)
    gate_calib_mode: str = "lum_legacy"  # "wiener" (ICML default), "fixed_wiener", "none", "lum_legacy"
    use_asymmetric_rgb_aug: bool = True
    apply_rgb_aug_to_baselines: bool = False  # True -> fair RGB degradation aug on ungated baselines
    event_anchored_fusion: bool = True
    collapse_event_bins: bool = False    # True -> 1-bin polarity sum (decouples 5-bin velocity vs 50Hz rate)
    causal_shortcut_ablation: bool = False  # True -> injects state_emb into AdaLN


class SinusoidalTimeEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class ActionExpertBlock(nn.Module):
    """Flow-Matching Action Expert block with optional dedicated fast Event Cross-Attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.05,
        dedicated_event_xattn: bool = False,
    ) -> None:
        super().__init__()
        self.dedicated_event_xattn = dedicated_event_xattn

        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm2 = nn.LayerNorm(d_model)
        self.cond_xattn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        if dedicated_event_xattn:
            self.norm_ev = nn.LayerNorm(d_model)
            self.event_xattn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.ev_gate = nn.Parameter(torch.full((1, 1, d_model), 0.25))

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

        self.ada_scale_shift = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model * 2),
        )

    def forward(
        self,
        x: torch.Tensor,
        cond_tokens: torch.Tensor,
        time_state_emb: torch.Tensor,
        event_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        scale, shift = self.ada_scale_shift(time_state_emb).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        x = x + self.self_attn(h, h, h, need_weights=False)[0]

        h2 = self.norm2(x)
        x = x + self.cond_xattn(h2, cond_tokens, cond_tokens, need_weights=False)[0]

        if self.dedicated_event_xattn and event_tokens is not None:
            h_ev = self.norm_ev(x)
            ev_out = self.event_xattn(h_ev, event_tokens, event_tokens, need_weights=False)[0]
            x = x + torch.tanh(self.ev_gate) * ev_out

        x = x + self.ffn(self.norm3(x))
        return x


class EventFlowVLA(nn.Module):
    """Unified V2 Flow-Matching VLA supporting B0/B1/B2/Ours-A/Ours-B ablations."""

    def __init__(self, cfg: EventVLAConfig) -> None:
        super().__init__()
        if cfg.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode '{cfg.mode}'. Must be one of {VALID_MODES}")
        self.cfg = cfg

        self.uses_rgb = cfg.mode in (
            "rgb_only",
            "rgb_history",
            "rgb_flow",
            "evla_adapter",
            "rgb_event_vlm",
            "rgb_event_expert",
            "rgb_event_gated",
        )
        self.uses_event = cfg.mode in ("event_only", "evla_adapter", "rgb_event_vlm", "rgb_event_expert", "rgb_event_gated")
        self.uses_flow = cfg.mode == "rgb_flow"
        self.uses_evla_adapter = cfg.mode == "evla_adapter"
        self.dedicated_event = cfg.mode == "rgb_event_expert"
        self.uses_reliability_gate = cfg.mode == "rgb_event_gated"
        self.last_rgb_gate_mean: float = 1.0

        # Pretrained VLM backbone (SigLIP-B/16 default, or CLIP-ViT-B/16 cross-backbone validation)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name)
        self._is_clip_backbone = "clip" in cfg.backbone_name.lower()
        if self._is_clip_backbone:
            vlm = CLIPModel.from_pretrained(cfg.backbone_name)
        else:
            vlm = SiglipModel.from_pretrained(cfg.backbone_name)
        self.vision_model = vlm.vision_model
        self.text_model = vlm.text_model
        v_dim = vlm.config.vision_config.hidden_size
        t_dim = vlm.config.text_config.hidden_size

        if cfg.freeze_text:
            for p in self.text_model.parameters():
                p.requires_grad = False
        if cfg.freeze_vision:
            for p in self.vision_model.parameters():
                p.requires_grad = False
            if self.uses_rgb and cfg.unfreeze_last_vision_layers > 0:
                layers = self.vision_model.encoder.layers
                for layer in layers[-cfg.unfreeze_last_vision_layers :]:
                    for p in layer.parameters():
                        p.requires_grad = True
                for p in self.vision_model.post_layernorm.parameters():
                    p.requires_grad = True

        self.text_proj = nn.Sequential(
            nn.LayerNorm(t_dim),
            nn.Linear(t_dim, cfg.d_model),
            nn.SiLU(inplace=True),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        # RGB 14x14 spatial branch (SigLIP semantics + FineRGBStem detail)
        rgb_map_dim = 256
        if self.uses_rgb:
            self.siglip_map_proj = nn.Sequential(
                nn.Conv2d(v_dim, 160, kernel_size=1, bias=False),
                nn.GroupNorm(8, 160),
                nn.SiLU(inplace=True),
            )
            self.fine_rgb_stem = FineRGBStem(out_dim=96, spatial_size=cfg.spatial_size)
            if cfg.mode == "rgb_history":
                self.rgb_hist_fuse = nn.Sequential(
                    nn.Conv2d(rgb_map_dim * cfg.rgb_history_len, rgb_map_dim, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(8, rgb_map_dim),
                    nn.SiLU(inplace=True),
                )

        # Event 14x14 spatial branch (5-bin voxel encoder for Ours/B2; 3-ch frame adapter for E-VLA baseline)
        ev_map_dim = 256
        if self.uses_evla_adapter:
            self.evla_adapter = EVLAEventAdapter(out_dim=rgb_map_dim, spatial_size=cfg.spatial_size)
        elif self.uses_event:
            self.event_encoder = EventVoxelEncoder(
                in_channels=cfg.event_channels,
                embed_dim=ev_map_dim,
                spatial_size=cfg.spatial_size,
            )

        # Optical flow branch (PUMA-style ECCV 2026 baseline)
        flow_map_dim = 128
        if self.uses_flow:
            self.flow_encoder = OpticalFlowEncoder(out_dim=flow_map_dim, spatial_size=cfg.spatial_size)

        # Reliability-Gated Spatial Fusion (Ours-V4 / ICML Wiener-Calibrated)
        if self.uses_reliability_gate:
            self.reliability_fusion = ReliabilityGatedFusion(
                rgb_dim=rgb_map_dim,
                ev_dim=ev_map_dim,
                out_dim=ev_map_dim,
                event_anchored=cfg.event_anchored_fusion,
                fixed_wiener_gate=(cfg.gate_calib_mode == "fixed_wiener"),
            )

        # Language-Guided Spatial Keypoint Binder
        if cfg.mode == "rgb_event_vlm":
            binder_in_dim = rgb_map_dim + ev_map_dim
        elif cfg.mode == "rgb_flow":
            binder_in_dim = rgb_map_dim + flow_map_dim
        elif cfg.mode in ("event_only", "rgb_event_gated"):
            binder_in_dim = ev_map_dim
        else:
            binder_in_dim = rgb_map_dim

        self.spatial_binder = LanguageSpatialBinder(
            in_dim=binder_in_dim,
            text_dim=cfg.d_model,
            out_dim=cfg.d_model,
            num_keypoints=cfg.num_keypoints,
        )

        # Ours-B: Language-Routed Fast Event Readout (uses VLM spatial attention maps to sample
        # event velocity features at the exact language-specified object locations + global motion)
        if self.dedicated_event:
            self.event_coord_proj = nn.Sequential(
                nn.Conv2d(ev_map_dim + 2, cfg.d_model, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, cfg.d_model),
                nn.SiLU(inplace=True),
            )
            self.event_routed_proj = nn.Sequential(
                nn.LayerNorm(cfg.d_model + 2),
                nn.Linear(cfg.d_model + 2, cfg.d_model),
                nn.SiLU(inplace=True),
                nn.Linear(cfg.d_model, cfg.d_model),
            )
            # Also extract 16 independent fast event keypoints (tracks fast motion even if VLM cached!)
            self.fast_ev_attn = nn.Conv2d(cfg.d_model, 16, kernel_size=1)
            self.fast_ev_proj = nn.Sequential(
                nn.LayerNorm(cfg.d_model + 2),
                nn.Linear(cfg.d_model + 2, cfg.d_model),
            )

        # Proprioceptive robot state encoder
        self.state_enc = nn.Sequential(
            nn.Linear(cfg.state_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        # Flow-Matching Action Expert
        self.time_embed = SinusoidalTimeEmbed(cfg.d_model)
        self.action_in_proj = nn.Linear(cfg.action_dim, cfg.d_model)
        self.chunk_pos_embed = nn.Parameter(torch.randn(1, cfg.chunk_size, cfg.d_model) * 0.02)

        self.expert_blocks = nn.ModuleList(
            [
                ActionExpertBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    dropout=cfg.dropout,
                    dedicated_event_xattn=self.dedicated_event,
                )
                for _ in range(cfg.n_expert_layers)
            ]
        )
        self.action_out_norm = nn.LayerNorm(cfg.d_model)
        self.action_out_proj = nn.Linear(cfg.d_model, cfg.action_dim)

        # Normalization buffers (relative or absolute action stats)
        self.register_buffer("action_mean", torch.zeros(cfg.action_dim))
        self.register_buffer("action_std", torch.ones(cfg.action_dim))
        self.register_buffer("state_mean", torch.zeros(cfg.state_dim))
        self.register_buffer("state_std", torch.ones(cfg.state_dim))

        self._text_cache: Dict[str, torch.Tensor] = {}

    def set_norm_stats(
        self,
        action_mean: List[float],
        action_std: List[float],
        state_mean: List[float],
        state_std: List[float],
    ) -> None:
        self.action_mean.copy_(torch.tensor(action_mean, dtype=torch.float32))
        self.action_std.copy_(torch.tensor(action_std, dtype=torch.float32))
        self.state_mean.copy_(torch.tensor(state_mean, dtype=torch.float32))
        self.state_std.copy_(torch.tensor(state_std, dtype=torch.float32))

    def _encode_rgb_map(self, rgb: torch.Tensor) -> torch.Tensor:
        """Encode (B, 3, H, W) or (B, K, 3, H, W) float images in [0, 1] -> (B, 256, 14, 14)."""
        is_seq = rgb.ndim == 5
        if is_seq:
            B, K, C, H, W = rgb.shape
            x = rgb.reshape(B * K, C, H, W)
        else:
            B, C, H, W = rgb.shape
            K = 1
            x = rgb

        # Fine high-res CNN detail branch
        fine_map = self.fine_rgb_stem(x)  # (B*K, 96, 14, 14)

        # Pretrained VLM 14x14 semantic patch map (SigLIP-B/16 or CLIP-ViT-B/16)
        x_224 = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False) if (H != 224 or W != 224) else x
        if self._is_clip_backbone:
            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            pix = (x_224 - mean) / std
            sig_out = self.vision_model(pixel_values=pix).last_hidden_state[:, 1:, :]  # strip [CLS] -> (B*K, 196, v_dim)
        else:
            sig_out = self.vision_model(pixel_values=(x_224 - 0.5) * 2.0).last_hidden_state  # (B*K, 196, v_dim)
        side = int(math.isqrt(sig_out.shape[1]))
        sig_map = sig_out.transpose(1, 2).reshape(B * K, -1, side, side)
        sig_map = self.siglip_map_proj(sig_map)  # (B*K, 160, 14, 14)

        combined = torch.cat([sig_map, fine_map], dim=1)  # (B*K, 256, 14, 14)
        if is_seq:
            combined = combined.reshape(B, K * combined.shape[1], self.cfg.spatial_size, self.cfg.spatial_size)
            combined = self.rgb_hist_fuse(combined)
        return combined

    def _encode_text(self, tasks: List[str], device: torch.device) -> torch.Tensor:
        """Encode prompt strings -> (B, D_model)."""
        missing = [t for t in set(tasks) if t not in self._text_cache]
        if missing:
            tok = self.tokenizer(
                missing, padding="max_length", truncation=True, max_length=32, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                t_out = self.text_model(**tok).pooler_output
            for s, vec in zip(missing, t_out):
                self._text_cache[s] = vec.detach().cpu()

        raw = torch.stack([self._text_cache[t] for t in tasks], dim=0).to(device)
        return self.text_proj(raw)  # (B, D)

    def _read_routed_event_tokens(
        self,
        event_voxel: torch.Tensor,
        vlm_attn_maps: torch.Tensor,
        vlm_coords: torch.Tensor,
    ) -> torch.Tensor:
        """Language-routed fast event readout: samples 14x14 event motion map at VLM-grounded
        spatial locations + extracts 16 independent fast motion keypoints."""
        ev_map = self.event_encoder.forward_map(event_voxel)  # (B, 256, 14, 14)
        B, _, H, W = ev_map.shape
        coord = _make_coord_grid(H, W, ev_map.device, ev_map.dtype).expand(B, -1, -1, -1)
        ev_feat = self.event_coord_proj(torch.cat([ev_map, coord], dim=1))  # (B, D, 14, 14)
        ev_flat = ev_feat.reshape(B, self.cfg.d_model, H * W).transpose(1, 2)  # (B, 196, D)

        # 1. Sample event motion directly under the VLM's language-grounded spatial attention maps
        #    Slightly dilate attention via 3x3 max-pool so fast moving object stays inside window even when VLM is cached!
        dilated_attn = F.max_pool2d(vlm_attn_maps, kernel_size=3, stride=1, padding=1)
        dilated_w = dilated_attn.reshape(B, dilated_attn.shape[1], H * W)
        dilated_w = dilated_w / (dilated_w.sum(dim=-1, keepdim=True) + 1e-6)
        routed_ev = torch.bmm(dilated_w, ev_flat)  # (B, K_kp, D)
        routed_tok = self.event_routed_proj(torch.cat([routed_ev, vlm_coords], dim=-1))

        # 2. Extract 16 fresh fast event soft-argmax keypoints (tracks instantaneous position at full rate)
        fast_w = F.softmax(self.fast_ev_attn(ev_feat).reshape(B, 16, H * W), dim=-1)
        coord_flat = coord.reshape(B, 2, H * W).transpose(1, 2)
        fast_coords = torch.bmm(fast_w, coord_flat)
        fast_pooled = torch.bmm(fast_w, ev_flat)
        fast_tok = self.fast_ev_proj(torch.cat([fast_pooled, fast_coords], dim=-1))

        return torch.cat([routed_tok, fast_tok], dim=1)  # (B, 48, D)

    def _apply_rgb_degrad_aug(self, rgb_in: torch.Tensor) -> torch.Tensor:
        """Asymmetric RGB Degradation Augmentation (15% extreme dim+noise, 15% full zero dropout)."""
        device = rgb_in.device
        B_rgb = rgb_in.shape[0]
        draw = torch.rand(B_rgb, device=device)
        dim_mask = draw < 0.15
        drop_mask = (draw >= 0.15) & (draw < 0.30)
        if dim_mask.any() or drop_mask.any():
            rgb_in = rgb_in.clone()
            if dim_mask.any():
                n_dim = int(dim_mask.sum().item())
                scales = torch.empty((n_dim, 1, 1, 1), device=device, dtype=rgb_in.dtype).uniform_(0.02, 0.12)
                noise = torch.randn_like(rgb_in[dim_mask]) * 0.03
                rgb_in[dim_mask] = (rgb_in[dim_mask] * scales + noise).clamp(0.0, 1.0)
            if drop_mask.any():
                rgb_in[drop_mask] = 0.0
        return rgb_in

    def encode_conditions(
        self,
        rgb: Optional[torch.Tensor],
        event_voxel: Optional[torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
        cached_vlm_bundle: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        device = state.device
        # Prevent causal confusion / proprioceptive shortcut learning:
        #   1. Only use [ee_x, ee_y, ee_z, grip] (never ee_vel!)
        #   2. Apply noise + 50% token dropout during training so the policy MUST read RGB/Event!
        if state.shape[-1] == 7 and self.cfg.state_dim == 4:
            state = torch.cat([state[..., :3], state[..., 6:7]], dim=-1)
        state_norm = (state - self.state_mean) / self.state_std
        if self.training:
            if self.cfg.state_noise_std > 0.0:
                state_norm = state_norm + torch.randn_like(state_norm) * (self.cfg.state_noise_std / self.state_std.clamp_min(1e-3))
            if self.cfg.state_dropout_prob > 0.0:
                keep_mask = (torch.rand(state_norm.shape[0], 1, device=device) > self.cfg.state_dropout_prob).to(state_norm.dtype)
                state_norm = state_norm * keep_mask
        state_emb = self.state_enc(state_norm)
        state_tok = state_emb.unsqueeze(1)

        if self.cfg.mode == "rgb_event_gated":
            if cached_vlm_bundle is not None:
                if len(cached_vlm_bundle) == 4:
                    rgb_map, rgb_quality, text_emb, wiener_g = cached_vlm_bundle
                else:
                    rgb_map, rgb_quality, text_emb = cached_vlm_bundle
                    wiener_g = None
            else:
                text_emb = self._encode_text(tasks, device)
                assert rgb is not None
                rgb_in = rgb
                if self.training and self.cfg.use_asymmetric_rgb_aug:
                    rgb_in = self._apply_rgb_degrad_aug(rgb_in)
                rgb_quality = compute_rgb_quality_map(rgb_in, spatial_size=self.cfg.spatial_size)
                wiener_g = None
                if self.cfg.gate_calib_mode in ("wiener", "fixed_wiener"):
                    # Replace raw luminance ch0 with albedo-invariant spatial Wiener SNR map!
                    wiener_g, w_map = compute_wiener_reliability(rgb_in, spatial_size=self.cfg.spatial_size)
                    rgb_quality = torch.cat([w_map, rgb_quality[:, 1:]], dim=1)
                rgb_map = self._encode_rgb_map(rgb_in)

            assert event_voxel is not None
            ev_in = event_voxel
            if self.cfg.collapse_event_bins and ev_in.shape[1] >= 4:
                # Parameter-matched 1-bin event frame ablation (destroys intra-window temporal velocity bins)
                half_c = ev_in.shape[1] // 2
                pos_sum = ev_in[:, :half_c].sum(dim=1, keepdim=True).expand(-1, half_c, -1, -1) / float(half_c)
                neg_sum = ev_in[:, half_c:].sum(dim=1, keepdim=True).expand(-1, half_c, -1, -1) / float(half_c)
                ev_in = torch.cat([pos_sum, neg_sum], dim=1)
            ev_map = self.event_encoder.forward_map(ev_in)
            fused_map, g_rgb = self.reliability_fusion(rgb_map, ev_map, rgb_quality, wiener_override=wiener_g)
            self.last_rgb_gate_mean = float(g_rgb.detach().mean().item())
            # Store tensors for zero-privilege self-supervised SNR gate calibration during training
            self._last_gate_tensor = g_rgb.mean(dim=(1, 2, 3))
            self._last_rgb_lum_tensor = rgb_quality[:, 0].mean(dim=(1, 2))
            self._last_wiener_tensor = wiener_g

            kp_tokens, attn_maps, coords = self.spatial_binder(fused_map, text_emb)
            vlm_tokens = torch.cat([text_emb.unsqueeze(1), kp_tokens], dim=1)
            cond_tokens = torch.cat([state_tok, vlm_tokens], dim=1)
            return cond_tokens, None, state_emb, (rgb_map, rgb_quality, text_emb, wiener_g)

        if self.cfg.mode == "rgb_event_expert":
            if cached_vlm_bundle is not None:
                vlm_tokens, attn_maps, coords = cached_vlm_bundle
            else:
                text_emb = self._encode_text(tasks, device)
                assert rgb is not None
                rgb_map = self._encode_rgb_map(rgb)
                kp_tokens, attn_maps, coords = self.spatial_binder(rgb_map, text_emb)
                vlm_tokens = torch.cat([text_emb.unsqueeze(1), kp_tokens], dim=1)

            assert event_voxel is not None
            ev_tokens = self._read_routed_event_tokens(event_voxel, attn_maps, coords)
            cond_tokens = torch.cat([state_tok, vlm_tokens], dim=1)
            return cond_tokens, ev_tokens, state_emb, (vlm_tokens, attn_maps, coords)

        # Single-pathway spatial binding modes: rgb_only, rgb_history, rgb_flow, event_only, evla_adapter, rgb_event_vlm
        text_emb = self._encode_text(tasks, device)
        if self.cfg.mode == "rgb_event_vlm":
            assert rgb is not None and event_voxel is not None
            rgb_in = self._apply_rgb_degrad_aug(rgb) if (self.training and self.cfg.apply_rgb_aug_to_baselines) else rgb
            rgb_map = self._encode_rgb_map(rgb_in)
            ev_map = self.event_encoder.forward_map(event_voxel)
            spatial_map = torch.cat([rgb_map, ev_map], dim=1)
        elif self.cfg.mode == "evla_adapter":
            assert rgb is not None and event_voxel is not None
            rgb_in = self._apply_rgb_degrad_aug(rgb) if (self.training and self.cfg.apply_rgb_aug_to_baselines) else rgb
            rgb_map = self._encode_rgb_map(rgb_in)
            if event_voxel.shape[1] == 3:
                ev_3ch = event_voxel
            else:
                half_c = event_voxel.shape[1] // 2
                pos_acc = event_voxel[:, :half_c].sum(dim=1, keepdim=True)
                neg_acc = event_voxel[:, half_c:].sum(dim=1, keepdim=True)
                ev_3ch = torch.cat([pos_acc, neg_acc, pos_acc - neg_acc], dim=1)
            spatial_map = rgb_map + self.evla_adapter(ev_3ch)
        elif self.cfg.mode == "rgb_flow":
            assert rgb is not None and event_voxel is not None
            rgb_map = self._encode_rgb_map(rgb)
            flow_map = self.flow_encoder(event_voxel)
            spatial_map = torch.cat([rgb_map, flow_map], dim=1)
        elif self.cfg.mode == "event_only":
            assert event_voxel is not None
            spatial_map = self.event_encoder.forward_map(event_voxel)
        else:
            assert rgb is not None
            spatial_map = self._encode_rgb_map(rgb)

        kp_tokens, attn_maps, coords = self.spatial_binder(spatial_map, text_emb)
        vlm_tokens = torch.cat([text_emb.unsqueeze(1), kp_tokens], dim=1)
        cond_tokens = torch.cat([state_tok, vlm_tokens], dim=1)
        return cond_tokens, None, state_emb, (vlm_tokens, attn_maps, coords)

    def extract_fused_features(
        self,
        rgb: Optional[torch.Tensor],
        event_voxel: Optional[torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
    ) -> torch.Tensor:
        """Mean-pooled conditioning vector (B, D) for velocity linear probing."""
        cond_tokens, ev_tokens, _, _ = self.encode_conditions(rgb, event_voxel, state, tasks)
        if ev_tokens is not None:
            return torch.cat([cond_tokens, ev_tokens], dim=1).mean(dim=1)
        return cond_tokens.mean(dim=1)

    def _to_target_actions(self, action_chunk_abs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if not self.cfg.use_relative_actions:
            return action_chunk_abs
        rel = action_chunk_abs.clone()
        rel[..., :3] = action_chunk_abs[..., :3] - state[:, None, :3]
        return rel

    def _from_target_actions(self, action_chunk_pred: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if not self.cfg.use_relative_actions:
            return action_chunk_pred
        abs_a = action_chunk_pred.clone()
        abs_a[..., :3] = action_chunk_pred[..., :3] + state[:, None, :3]
        return abs_a

    def _predict_velocity(
        self,
        noisy_actions: torch.Tensor,
        tau: torch.Tensor,
        cond_tokens: torch.Tensor,
        event_tokens: Optional[torch.Tensor],
        state_emb: torch.Tensor,
    ) -> torch.Tensor:
        # AdaLN depends ONLY on diffusion/flow time tau (NEVER state_emb!) to kill proprioceptive shortcuts
        # (unless explicitly running the causal_shortcut_ablation diagnostic!)
        t_emb = self.time_embed(tau) + state_emb if self.cfg.causal_shortcut_ablation else self.time_embed(tau)
        x = self.action_in_proj(noisy_actions) + self.chunk_pos_embed
        for blk in self.expert_blocks:
            x = blk(x, cond_tokens, t_emb, event_tokens=event_tokens)
        return self.action_out_proj(self.action_out_norm(x))

    def compute_loss(
        self,
        rgb: Optional[torch.Tensor],
        event_voxel: Optional[torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
        action_chunk_abs: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B = state.shape[0]
        device = state.device

        a_target = self._to_target_actions(action_chunk_abs, state)
        a_norm = (a_target - self.action_mean) / self.action_std
        eps = torch.randn_like(a_norm)
        tau = torch.distributions.Beta(1.5, 1.0).sample((B,)).to(device)
        tau_expand = tau.view(B, 1, 1)

        x_tau = (1.0 - tau_expand) * eps + tau_expand * a_norm
        u_target = a_norm - eps

        cond_tokens, ev_tokens, state_emb, _ = self.encode_conditions(rgb, event_voxel, state, tasks)
        v_pred = self._predict_velocity(x_tau, tau, cond_tokens, ev_tokens, state_emb)

        loss = F.mse_loss(v_pred, u_target)
        metrics = {"flow_mse": float(loss.item())}
        if self.uses_reliability_gate and self.training and hasattr(self, "_last_gate_tensor"):
            mode = self.cfg.gate_calib_mode
            if mode == "wiener" and getattr(self, "_last_wiener_tensor", None) is not None:
                # Scene-albedo-invariant, zero-threshold Bayesian/Wiener SNR self-calibration
                g_target = self._last_wiener_tensor.detach()
                gate_reg = F.mse_loss(self._last_gate_tensor, g_target)
                loss = loss + 0.08 * gate_reg
                metrics["gate_reg"] = float(gate_reg.item())
            elif mode == "lum_legacy":
                lum_g = self._last_rgb_lum_tensor.detach()
                g_target = torch.sigmoid(50.0 * (lum_g - 0.118))
                gate_reg = F.mse_loss(self._last_gate_tensor, g_target)
                loss = loss + 0.08 * gate_reg
                metrics["gate_reg"] = float(gate_reg.item())
        return loss, metrics

    @torch.no_grad()
    def sample_action_chunk(
        self,
        rgb: Optional[torch.Tensor],
        event_voxel: Optional[torch.Tensor],
        state: torch.Tensor,
        tasks: List[str],
        cached_vlm_tokens: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        flow_steps: Optional[int] = None,
        num_samples: int = 4,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        B = state.shape[0]
        device = state.device
        steps = flow_steps or self.cfg.flow_steps

        cond_tokens, ev_tokens, state_emb, vlm_bundle = self.encode_conditions(
            rgb, event_voxel, state, tasks, cached_vlm_bundle=cached_vlm_tokens
        )

        # Parallel multi-sample ODE averaging cuts flow-sampling jitter with <1 ms GPU overhead
        K = max(1, int(num_samples))
        if K > 1:
            cond_rep = cond_tokens.repeat_interleave(K, dim=0)
            ev_rep = ev_tokens.repeat_interleave(K, dim=0) if ev_tokens is not None else None
            state_rep = state_emb.repeat_interleave(K, dim=0)
            x = torch.randn(B * K, self.cfg.chunk_size, self.cfg.action_dim, device=device)
        else:
            cond_rep, ev_rep, state_rep = cond_tokens, ev_tokens, state_emb
            x = torch.randn(B, self.cfg.chunk_size, self.cfg.action_dim, device=device)

        dt = 1.0 / steps
        for s in range(steps):
            tau = torch.full((x.shape[0],), s * dt, device=device, dtype=torch.float32)
            v = self._predict_velocity(x, tau, cond_rep, ev_rep, state_rep)
            x = x + dt * v

        if K > 1:
            x = x.reshape(B, K, self.cfg.chunk_size, self.cfg.action_dim).mean(dim=1)

        pred_target = x * self.action_std + self.action_mean
        actions_abs = self._from_target_actions(pred_target, state)
        return actions_abs, vlm_bundle
