"""Orchestrate V4 50 Hz High-Frequency + Adaptive Reliability-Gated Event-VLA experiments."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs" / "sim_highspeed_50hz.yaml"


def run_step(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 78}\n>>> {title}\n{'=' * 78}", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("HF_HUB_OFFLINE", "1")
    subprocess.run(cmd, check=True, env=env)
    print(f"<<< Finished {title} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default=str(ROOT / "data" / "trackA_50hz_v4"))
    parser.add_argument("--train-root", type=str, default=str(ROOT / "outputs" / "train_v4_50hz"))
    parser.add_argument("--eval-root", type=str, default=str(ROOT / "outputs" / "eval_v4_50hz"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=24)
    parser.add_argument("--flow-steps", type=int, default=6)
    parser.add_argument("--episodes-per-tier", type=int, default=20)
    parser.add_argument("--episodes-per-speed", type=int, default=12)
    parser.add_argument("--episodes-per-light", type=int, default=12)
    parser.add_argument("--run-async", action="store_true")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["rgb_event_gated", "event_only", "rgb_event_vlm", "rgb_only", "rgb_history"],
    )
    args = parser.parse_args()

    py = sys.executable
    train_root = Path(args.train_root)
    eval_root = Path(args.eval_root)
    web_dir = ROOT / "outputs" / "sim_verify"

    for mode in args.modes:
        train_out = train_root / mode
        eval_out = eval_root / f"{mode}.json"

        # Physically faithful replanning rate:
        #   - High-frequency 50 Hz Event policies replan at FULL 50 Hz (replan_steps=1, every 20 ms)
        #   - 25 Hz RGB baselines (RGB-Only, RGB-History, PUMA RGB+Flow) & Sync 25 Hz E-VLA replan at 25 Hz (replan_steps=2)
        replan_steps = 2 if mode in ("rgb_only", "rgb_history", "rgb_flow", "evla_adapter") else 1

        run_step(
            [
                py,
                str(ROOT / "scripts" / "train_vla.py"),
                "--dataset-dir",
                args.dataset_dir,
                "--mode",
                mode,
                "--out-dir",
                str(train_out),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--chunk-size",
                str(args.chunk_size),
                "--flow-steps",
                str(args.flow_steps),
            ],
            title=f"Train V4 50Hz {mode}",
        )

        run_step(
            [
                py,
                str(ROOT / "src" / "eval" / "evaluate_closed_loop.py"),
                "--config",
                str(CFG_PATH),
                "--ckpt",
                str(train_out / "best.pt"),
                "--episodes-per-tier",
                str(args.episodes_per_tier),
                "--episodes-per-speed",
                str(args.episodes_per_speed),
                "--episodes-per-light",
                str(args.episodes_per_light),
                "--replan-steps",
                str(replan_steps),
                "--flow-samples",
                "4",
                "--flow-steps",
                str(args.flow_steps),
                "--save-video-dir",
                str(web_dir),
                "--run-tag",
                f"v4_{mode}",
                "--out-json",
                str(eval_out),
            ],
            title=f"Evaluate V4 50Hz {mode} (replan_steps={replan_steps})",
        )

        for p in web_dir.glob(f"policy_v4_{mode}_*.mp4"):
            target = web_dir / p.name.replace(f"policy_v4_{mode}_", f"v4_policy_{mode}_")
            p.replace(target)

        run_step(
            [
                py,
                str(ROOT / "scripts" / "build_v4_dashboard.py"),
                "--train-dir",
                str(train_root),
                "--eval-dir",
                str(eval_root),
            ],
            title=f"Update V4 Dashboard ({mode})",
        )

    gated_ckpt = train_root / "rgb_event_gated" / "best.pt"
    if args.run_async and gated_ckpt.exists():
        run_step(
            [
                py,
                str(ROOT / "src" / "eval" / "evaluate_closed_loop.py"),
                "--config",
                str(CFG_PATH),
                "--ckpt",
                str(gated_ckpt),
                "--episodes-per-tier",
                str(args.episodes_per_tier),
                "--episodes-per-speed",
                str(args.episodes_per_speed),
                "--episodes-per-light",
                str(args.episodes_per_light),
                "--replan-steps",
                "1",
                "--flow-samples",
                "4",
                "--flow-steps",
                str(args.flow_steps),
                "--vlm-cache-interval",
                "5",
                "--save-video-dir",
                str(web_dir),
                "--run-tag",
                "v4_rgb_event_gated_async5",
                "--out-json",
                str(eval_root / "rgb_event_gated_async5.json"),
            ],
            title="Evaluate V4 rgb_event_gated Async (10Hz VLM + 50Hz Event)",
        )
        for p in web_dir.glob("policy_v4_rgb_event_gated_async5_*.mp4"):
            target = web_dir / p.name.replace(
                "policy_v4_rgb_event_gated_async5_", "v4_policy_rgb_event_gated_async5_"
            )
            p.replace(target)
        run_step(
            [
                py,
                str(ROOT / "scripts" / "build_v4_dashboard.py"),
                "--train-dir",
                str(train_root),
                "--eval-dir",
                str(eval_root),
            ],
            title="Final V4 Dashboard Refresh",
        )

    print("\nALL V4 50Hz EXPERIMENTS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
