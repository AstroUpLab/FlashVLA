"""Physically-grounded synchronized RGB (motion-blurred) and DVS/EVK4 Event Camera simulator.

Given a burst of high-FPS subframes rendered inside one policy control step:
1. RGB camera integrates subframes over its shutter exposure window -> physically realistic
   motion blur, illumination scaling, and readout noise.
2. Event camera integrates continuous log-intensity changes across subframes with per-pixel
   contrast threshold mismatch, refractory period, and sparse background activity noise ->
   polarity-separated Spatio-Temporal Voxel Grid & 3-channel Time Surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class RGBSensorConfig:
    exposure_ms: float = 28.0
    light_scale: float = 1.0
    read_noise_std: float = 0.01


@dataclass
class EventSensorConfig:
    c_pos: float = 0.22
    c_neg: float = 0.22
    c_std: float = 0.02
    log_eps: float = 0.03
    refractory_ms: float = 1.0
    noise_rate_hz: float = 0.5
    num_voxel_bins: int = 5


def _rgb_to_luminance(img_float01: np.ndarray) -> np.ndarray:
    """Convert HxWx3 float32 image in [0, 1] to Rec.709 luminance."""
    return (
        0.2126 * img_float01[..., 0]
        + 0.7152 * img_float01[..., 1]
        + 0.0722 * img_float01[..., 2]
    ).astype(np.float32)


class PhysicalCameraPair:
    """Synchronized motion-blurred RGB + Prophesee-style Event Camera simulator."""

    def __init__(
        self,
        height: int,
        width: int,
        rgb_cfg: Optional[RGBSensorConfig] = None,
        event_cfg: Optional[EventSensorConfig] = None,
        seed: int = 0,
    ) -> None:
        self.height = height
        self.width = width
        self.rgb_cfg = rgb_cfg or RGBSensorConfig()
        self.event_cfg = event_cfg or EventSensorConfig()
        self.rng = np.random.default_rng(seed)

        # Per-pixel fixed-pattern threshold mismatch (mimics real DVS/EVK4 pixel non-uniformity)
        self.c_pos_map = np.clip(
            self.rng.normal(self.event_cfg.c_pos, self.event_cfg.c_std, size=(height, width)),
            0.08,
            0.60,
        ).astype(np.float32)
        self.c_neg_map = np.clip(
            self.rng.normal(self.event_cfg.c_neg, self.event_cfg.c_std, size=(height, width)),
            0.08,
            0.60,
        ).astype(np.float32)

        self._log_ref: Optional[np.ndarray] = None
        self._last_event_t: Optional[np.ndarray] = None

    def reset(
        self,
        init_event_frame_u8: np.ndarray,
        t0: float = 0.0,
        rgb_cfg: Optional[RGBSensorConfig] = None,
        event_cfg: Optional[EventSensorConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Reset reference log-intensity state at episode start."""
        if rgb_cfg is not None:
            self.rgb_cfg = rgb_cfg
        if event_cfg is not None:
            self.event_cfg = event_cfg
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        img_f = init_event_frame_u8.astype(np.float32) / 255.0
        lum = _rgb_to_luminance(img_f) * float(self.rgb_cfg.light_scale)
        self._log_ref = np.log(np.maximum(lum, 0.0) + self.event_cfg.log_eps).astype(np.float32)
        self._last_event_t = np.full((self.height, self.width), t0 - 1.0, dtype=np.float64)

    def step(
        self,
        rgb_subframes_u8: np.ndarray,
        subframe_times: np.ndarray,
        event_subframes_u8: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray | dict]:
        """Process a burst of high-FPS subframes from one control step.

        Args:
            rgb_subframes_u8: (N, H, W, 3) uint8 frames from the RGB camera.
            subframe_times: (N,) float64 timestamps in seconds (monotonically increasing).
            event_subframes_u8: Optional (N, H, W, 3) uint8 frames from a separate offset EVK4
                camera. If None, uses rgb_subframes_u8 (co-located rig).

        Returns:
            dict containing:
              - rgb: (H, W, 3) uint8 motion-blurred + illumination-scaled RGB image
              - rgb_clean_last: (H, W, 3) uint8 sharp reference frame (last subframe, full light)
              - event_voxel: (2*B, H, W) float32 polarity-separated temporal voxel grid
              - event_signed_voxel: (B, H, W) float32 signed temporal voxel grid
              - event_time_surface: (3, H, W) float32 [pos_norm, neg_norm, recency] in [0, 1]
              - event_stats: dict with counts and event rate
        """
        assert rgb_subframes_u8.ndim == 4 and rgb_subframes_u8.shape[1:3] == (self.height, self.width)
        n_sub = rgb_subframes_u8.shape[0]
        assert len(subframe_times) == n_sub

        ev_frames = rgb_subframes_u8 if event_subframes_u8 is None else event_subframes_u8
        if self._log_ref is None:
            self.reset(ev_frames[0], t0=float(subframe_times[0]))

        # --- 1. Motion-blurred, illumination-scaled RGB integration ---
        t_end = float(subframe_times[-1])
        t_start_window = float(subframe_times[0])
        exposure_s = max(self.rgb_cfg.exposure_ms / 1000.0, 1e-6)
        exp_mask = subframe_times >= (t_end - exposure_s - 1e-9)
        if not np.any(exp_mask):
            exp_mask[-1] = True

        # Convert sRGB -> linear approx (gamma 2.2) before temporal averaging for physical blur
        selected = rgb_subframes_u8[exp_mask].astype(np.float32) / 255.0
        linear_avg = np.mean(np.power(selected, 2.2), axis=0)
        linear_scaled = linear_avg * float(self.rgb_cfg.light_scale)
        # Apply sensor readout noise in linear domain then map back to sRGB
        if self.rgb_cfg.read_noise_std > 0.0:
            noise = self.rng.normal(0.0, self.rgb_cfg.read_noise_std, size=linear_scaled.shape).astype(
                np.float32
            )
            linear_scaled = np.clip(linear_scaled + noise, 0.0, 1.0)
        else:
            linear_scaled = np.clip(linear_scaled, 0.0, 1.0)
        rgb_srgb = np.power(linear_scaled, 1.0 / 2.2)
        rgb_u8 = np.clip(np.round(rgb_srgb * 255.0), 0, 255).astype(np.uint8)

        # --- 2. Vectorized Event Stream & Spatio-Temporal Voxel Accumulation ---
        n_bins = self.event_cfg.num_voxel_bins
        pos_voxel = np.zeros((n_bins, self.height, self.width), dtype=np.float32)
        neg_voxel = np.zeros((n_bins, self.height, self.width), dtype=np.float32)
        last_ts_map = np.zeros((self.height, self.width), dtype=np.float32)  # normalized [0, 1] in window

        refr_s = self.event_cfg.refractory_ms / 1000.0
        window_dur = max(t_end - t_start_window, 1e-6)
        dt_sub = window_dur / max(n_sub, 1)
        ba_prob = float(self.event_cfg.noise_rate_hz) * dt_sub

        total_pos = 0
        total_neg = 0

        for idx in range(n_sub):
            t_cur = float(subframe_times[idx])
            frame_f = ev_frames[idx].astype(np.float32) / 255.0
            lum = _rgb_to_luminance(frame_f) * float(self.rgb_cfg.light_scale)
            log_cur = np.log(np.maximum(lum, 0.0) + self.event_cfg.log_eps).astype(np.float32)

            diff = log_cur - self._log_ref
            ready = (t_cur - self._last_event_t) >= refr_s

            pos_mask = ready & (diff >= self.c_pos_map)
            neg_mask = ready & (diff <= -self.c_neg_map)

            # Quantized event counts per threshold crossing (capped to avoid numerical blowup)
            pos_cnt = np.zeros((self.height, self.width), dtype=np.float32)
            neg_cnt = np.zeros((self.height, self.width), dtype=np.float32)

            if np.any(pos_mask):
                n_ev = np.minimum(np.floor(diff[pos_mask] / self.c_pos_map[pos_mask]), 5.0)
                pos_cnt[pos_mask] = n_ev
                self._log_ref[pos_mask] += n_ev * self.c_pos_map[pos_mask]
                self._last_event_t[pos_mask] = t_cur

            if np.any(neg_mask):
                n_ev = np.minimum(np.floor((-diff[neg_mask]) / self.c_neg_map[neg_mask]), 5.0)
                neg_cnt[neg_mask] = n_ev
                self._log_ref[neg_mask] -= n_ev * self.c_neg_map[neg_mask]
                self._last_event_t[neg_mask] = t_cur

            # Optional sparse background activity noise (EVK4 thermal/leakage events)
            if ba_prob > 0.0:
                ba_draw = self.rng.random((self.height, self.width))
                ba_pos = ba_draw < (0.5 * ba_prob)
                ba_neg = (ba_draw >= (0.5 * ba_prob)) & (ba_draw < ba_prob)
                pos_cnt[ba_pos] += 1.0
                neg_cnt[ba_neg] += 1.0

            # Linear temporal binning into [0, n_bins - 1]
            t_norm = float(np.clip((t_cur - t_start_window) / window_dur, 0.0, 1.0))
            bin_pos = t_norm * (n_bins - 1)
            b0 = int(np.floor(bin_pos))
            b1 = min(b0 + 1, n_bins - 1)
            w1 = bin_pos - b0
            w0 = 1.0 - w1

            pos_voxel[b0] += w0 * pos_cnt
            pos_voxel[b1] += w1 * pos_cnt
            neg_voxel[b0] += w0 * neg_cnt
            neg_voxel[b1] += w1 * neg_cnt

            fired = (pos_cnt > 0.0) | (neg_cnt > 0.0)
            if np.any(fired):
                last_ts_map[fired] = max(t_norm, 1e-3)

            total_pos += int(np.sum(pos_cnt))
            total_neg += int(np.sum(neg_cnt))

        # Compress event counts gently with log1p for neural-network stability
        pos_voxel_norm = np.log1p(pos_voxel).astype(np.float32)
        neg_voxel_norm = np.log1p(neg_voxel).astype(np.float32)
        event_voxel = np.concatenate([pos_voxel_norm, neg_voxel_norm], axis=0)  # (2*B, H, W)
        event_signed_voxel = (pos_voxel_norm - neg_voxel_norm).astype(np.float32)  # (B, H, W)

        # 3-channel Event Time Surface in [0, 1]: [pos_activity, neg_activity, recency]
        pos_sum = np.sum(pos_voxel, axis=0)
        neg_sum = np.sum(neg_voxel, axis=0)
        pos_ch = np.clip(np.log1p(pos_sum) / np.log1p(6.0), 0.0, 1.0)
        neg_ch = np.clip(np.log1p(neg_sum) / np.log1p(6.0), 0.0, 1.0)
        event_time_surface = np.stack([pos_ch, neg_ch, last_ts_map], axis=0).astype(np.float32)

        return {
            "rgb": rgb_u8,
            "rgb_clean_last": rgb_subframes_u8[-1].copy(),
            "event_voxel": event_voxel,
            "event_signed_voxel": event_signed_voxel,
            "event_time_surface": event_time_surface,
            "event_stats": {
                "num_pos": total_pos,
                "num_neg": total_neg,
                "total_events": total_pos + total_neg,
                "event_rate_keps": (total_pos + total_neg) / max(window_dur, 1e-6) / 1000.0,
            },
        }


def render_event_rgb_vis(event_time_surface: np.ndarray) -> np.ndarray:
    """Render a (3, H, W) event time surface into an intuitive RGB visualization uint8 image.

    Red = positive brightness change (leading edge), Blue = negative (trailing edge),
    brighter intensity = stronger/more recent event activity.
    """
    pos = event_time_surface[0]
    neg = event_time_surface[1]
    recency = event_time_surface[2]
    vis = np.zeros((pos.shape[0], pos.shape[1], 3), dtype=np.float32)
    # Dark charcoal background makes leading/trailing polarity edges pop clearly
    vis[..., :] = 0.06
    vis[..., 0] = np.clip(0.06 + pos * (0.45 + 0.55 * recency), 0.0, 1.0)
    vis[..., 1] = np.clip(0.06 + 0.25 * (pos + neg) * recency, 0.0, 1.0)
    vis[..., 2] = np.clip(0.06 + neg * (0.45 + 0.55 * recency), 0.0, 1.0)
    return np.clip(np.round(vis * 255.0), 0, 255).astype(np.uint8)
