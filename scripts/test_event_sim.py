"""Unit tests for the physically-grounded RGB + Event Camera simulator."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sim.event_camera import EventSensorConfig, PhysicalCameraPair, RGBSensorConfig


def test_moving_square_blur_and_polarity() -> None:
    H, W = 128, 128
    cam = PhysicalCameraPair(
        height=H,
        width=W,
        rgb_cfg=RGBSensorConfig(exposure_ms=32.0, light_scale=1.0, read_noise_std=0.0),
        event_cfg=EventSensorConfig(c_pos=0.22, c_neg=0.22, c_std=0.0, noise_rate_hz=0.0, num_voxel_bins=5),
        seed=42,
    )

    # Render a bright white square moving rightward by 24 pixels across 12 subframes (50 ms)
    n_sub = 12
    subframes = np.full((n_sub, H, W, 3), 25, dtype=np.uint8)
    times = np.linspace(0.0, 0.050, n_sub)
    for k in range(n_sub):
        x0 = 20 + k * 2
        subframes[k, 50:74, x0 : x0 + 24, :] = 230

    cam.reset(subframes[0], t0=0.0)
    out = cam.step(subframes, times)

    assert out["rgb"].shape == (H, W, 3)
    assert out["event_voxel"].shape == (10, H, W)
    assert out["event_signed_voxel"].shape == (5, H, W)
    assert out["event_time_surface"].shape == (3, H, W)

    # Leading edge (right side of moving square) must produce positive events; trailing edge negative
    pos_map = out["event_voxel"][:5].sum(axis=0)
    neg_map = out["event_voxel"][5:].sum(axis=0)
    pos_x_mean = np.sum(pos_map * np.arange(W)[None, :]) / (np.sum(pos_map) + 1e-6)
    neg_x_mean = np.sum(neg_map * np.arange(W)[None, :]) / (np.sum(neg_map) + 1e-6)
    assert pos_x_mean > neg_x_mean + 10.0, f"Expected leading edge ahead of trailing: {pos_x_mean:.1f} vs {neg_x_mean:.1f}"

    # Verify temporal voxel progression: later bins should have higher mean x than earlier bins
    bin_xs = []
    for b in range(5):
        m = out["event_voxel"][b]
        bin_xs.append(float(np.sum(m * np.arange(W)[None, :]) / (np.sum(m) + 1e-6)))
    assert bin_xs[-1] > bin_xs[0] + 10.0, f"Temporal bins did not track rightward motion: {bin_xs}"

    # Verify motion blur reduces peak sharpness compared to last crisp frame
    sharp_edge = np.max(np.abs(np.diff(out["rgb_clean_last"][62, :, 0].astype(np.float32))))
    blur_edge = np.max(np.abs(np.diff(out["rgb"][62, :, 0].astype(np.float32))))
    assert blur_edge < sharp_edge * 0.6, f"Expected clear motion blur: blur={blur_edge:.1f}, sharp={sharp_edge:.1f}"

    print(
        f"[PASS] Event camera unit test passed! pos_x={pos_x_mean:.1f}, neg_x={neg_x_mean:.1f}, "
        f"bin_xs={[round(x, 1) for x in bin_xs]}, blur_edge={blur_edge:.1f} < sharp_edge={sharp_edge:.1f}"
    )


if __name__ == "__main__":
    test_moving_square_blur_and_polarity()
