"""Fast dense optical flow utility for the PUMA-style (ECCV 2026) RGB+Optical-Flow VLA baseline."""

from __future__ import annotations

import cv2
import numpy as np


def compute_dense_optical_flow(
    prev_rgb_u8: np.ndarray,
    cur_rgb_u8: np.ndarray,
    out_size: int = 128,
) -> np.ndarray:
    """Compute 2-channel dense Farneback optical flow (2, out_size, out_size) float32
    from two consecutive RGB uint8 frames (H, W, 3).
    """
    prev_gray = cv2.cvtColor(prev_rgb_u8, cv2.COLOR_RGB2GRAY)
    cur_gray = cv2.cvtColor(cur_rgb_u8, cv2.COLOR_RGB2GRAY)
    if prev_gray.shape[0] != out_size or prev_gray.shape[1] != out_size:
        prev_gray = cv2.resize(prev_gray, (out_size, out_size), interpolation=cv2.INTER_AREA)
        cur_gray = cv2.resize(cur_gray, (out_size, out_size), interpolation=cv2.INTER_AREA)

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        cur_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=11,
        iterations=3,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )
    # Normalize pixel displacement gently to ~[-2, 2] range for neural stability
    flow_norm = np.clip(flow / 8.0, -4.0, 4.0).transpose(2, 0, 1).astype(np.float32)
    return flow_norm
