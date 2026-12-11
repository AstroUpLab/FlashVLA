"""Milestone 1 Verification: Run Intercept Expert across L1/L2/L3 tiers and export visual diagnostics.

Generates:
- Per-tier expert success rate and interception metrics.
- Side-by-side comparison PNGs (Blurred RGB vs Event Time-Surface vs Temporal Voxel Bins).
- An MP4 rollout video showing fast dynamic grasping under motion blur & dark lighting.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sim.dynamic_grasp_env import DynamicSemanticGraspEnv
from src.sim.event_camera import render_event_rgb_vis
from src.sim.intercept_expert import InterceptExpertPolicy


def make_side_by_side_frame(obs: dict, phase: str, tier: str, speed: float, step: int) -> np.ndarray:
    """Create a 1x3 RGB visual strip: [Blurred RGB | Event Time Surface | Signed Voxel Motion]."""
    rgb = obs["rgb"]
    ev_vis = render_event_rgb_vis(obs["event_time_surface"])

    # Visualize temporal progression across the 5 voxel bins by color-coding early->late bins
    signed_vox = obs["event_signed_voxel"]  # (5, H, W)
    mag = np.abs(signed_vox)
    H, W = rgb.shape[:2]
    # Map bin 0..4 to blue -> cyan -> green -> yellow -> red
    bin_colors = np.array(
        [
            [0.2, 0.4, 1.0],
            [0.1, 0.8, 0.9],
            [0.2, 0.9, 0.3],
            [1.0, 0.85, 0.1],
            [1.0, 0.25, 0.2],
        ],
        dtype=np.float32,
    )
    vox_rgb = np.full((H, W, 3), 0.06, dtype=np.float32)
    for b in range(min(5, mag.shape[0])):
        w = np.clip(mag[b] / 1.5, 0.0, 1.0)[..., None]
        vox_rgb = np.maximum(vox_rgb, 0.06 + w * bin_colors[b][None, None, :])
    vox_u8 = np.clip(np.round(vox_rgb * 255.0), 0, 255).astype(np.uint8)

    strip = np.concatenate([rgb, ev_vis, vox_u8], axis=1)
    return strip


def save_snapshot_figure(obs: dict, ep_cfg: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), dpi=140)
    axes[0].imshow(obs["rgb_clean"])
    axes[0].set_title("Ideal Clean RGB\n(Oracle Reference)")
    axes[1].imshow(obs["rgb"])
    axes[1].set_title(
        f"Physical RGB\n(blur={ep_cfg['exposure_ms']:.0f}ms, light={ep_cfg['light_scale']:.2f})"
    )
    axes[2].imshow(render_event_rgb_vis(obs["event_time_surface"]))
    axes[2].set_title("Event Time-Surface\n(Red:+ / Blue:-)")

    # Temporal bins RGB encoding
    signed_vox = obs["event_signed_voxel"]
    mag = np.abs(signed_vox)
    H, W = obs["rgb"].shape[:2]
    bin_colors = np.array(
        [[0.2, 0.4, 1.0], [0.1, 0.8, 0.9], [0.2, 0.9, 0.3], [1.0, 0.85, 0.1], [1.0, 0.25, 0.2]],
        dtype=np.float32,
    )
    vox_rgb = np.full((H, W, 3), 0.06, dtype=np.float32)
    for b in range(min(5, mag.shape[0])):
        vox_rgb = np.maximum(vox_rgb, 0.06 + np.clip(mag[b] / 1.5, 0.0, 1.0)[..., None] * bin_colors[b])
    axes[3].imshow(np.clip(vox_rgb, 0.0, 1.0))
    axes[3].set_title("5-Bin Temporal Voxel\n(Blue=Early -> Red=Late)")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Tier: {ep_cfg['tier']} | Prompt: \"{ep_cfg['prompt']}\" | Speed: {ep_cfg['speed']:.2f} m/s",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MuJoCo Dynamic Grasp Sim + Event Camera + Expert")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--episodes-per-tier", type=int, default=10)
    parser.add_argument("--out-dir", type=str, default="outputs/sim_verify")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = DynamicSemanticGraspEnv(config_path=args.config, seed=args.seed)
    expert = InterceptExpertPolicy()

    tiers = list(env.cfg["task"]["tiers"].keys())
    print("=" * 72)
    print("Verification: MuJoCo Dynamic Grasp + Event Camera + Expert")
    print("=" * 72)

    for tier_idx, tier in enumerate(tiers):
        successes = 0
        wrong_objs = 0
        steps_to_success: List[int] = []
        event_rates: List[float] = []
        measured_speeds: List[float] = []
        video_frames: List[np.ndarray] = []
        saved_snapshot = False

        for ep in range(args.episodes_per_tier):
            obs, info = env.reset(tier=tier, seed=args.seed + tier_idx * 100 + ep)
            ep_cfg = info["episode_config"]
            expert.reset()

            for step_idx in range(env.max_steps):
                action, phase = expert.act(env)
                if step_idx == 5:
                    _, tv = env.get_object_pos_vel(env.target_obj_name)
                    measured_speeds.append(float(np.linalg.norm(tv[:2])))
                obs, reward, terminated, truncated, step_info = env.step(action)
                event_rates.append(step_info["event_stats"]["event_rate_keps"])

                if ep == 0:
                    video_frames.append(
                        make_side_by_side_frame(obs, phase, tier, ep_cfg["speed"], step_idx)
                    )
                    # Capture mid-motion snapshot during approach/descent
                    if not saved_snapshot and step_idx == 8:
                        save_snapshot_figure(obs, ep_cfg, out_dir / f"snapshot_{tier}.png")
                        saved_snapshot = True

                if terminated or truncated:
                    if step_info["target_lifted"]:
                        successes += 1
                        steps_to_success.append(step_idx + 1)
                    if step_info["wrong_object_lifted"]:
                        wrong_objs += 1
                    break

        if video_frames:
            vid_path = out_dir / f"rollout_{tier}.mp4"
            imageio.mimsave(vid_path, video_frames, fps=env.control_hz)

        sr = 100.0 * successes / args.episodes_per_tier
        avg_steps = float(np.mean(steps_to_success)) if steps_to_success else float("nan")
        avg_keps = float(np.mean(event_rates)) if event_rates else 0.0
        avg_spd = float(np.mean(measured_speeds)) if measured_speeds else 0.0
        print(
            f"[{tier:15s}] Expert Success: {successes}/{args.episodes_per_tier} ({sr:5.1f}%) | "
            f"WrongObj: {wrong_objs} | AvgSteps: {avg_steps:5.1f} | "
            f"RealSpeed: {avg_spd:.2f} m/s | AvgEvents: {avg_keps:6.1f} kEv/s"
        )

    env.close()
    print("-" * 72)
    print(f"Visual diagnostics saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
