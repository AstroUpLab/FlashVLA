"""Orchestrate V3 Track A (High-Speed & Extreme Low-Light) Event-VLA experiments."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs" / "sim_highspeed_trackA.yaml"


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
    parser.add_argument("--dataset-dir", type=str, default=str(ROOT / "data" / "trackA_v3"))
    parser.add_argument("--train-root", type=str, default=str(ROOT / "outputs" / "train_trackA"))
    parser.add_argument("--eval-root", type=str, default=str(ROOT / "outputs" / "eval_trackA"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--episodes-per-tier", type=int, default=20)
    parser.add_argument("--episodes-per-speed", type=int, default=12)
    parser.add_argument("--episodes-per-light", type=int, default=12)
    parser.add_argument("--run-async", action="store_true")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["rgb_event_vlm", "event_only", "rgb_only", "rgb_history", "rgb_event_expert"],
    )
    args = parser.parse_args()

    py = sys.executable
    train_root = Path(args.train_root)
    eval_root = Path(args.eval_root)
    web_dir = ROOT / "outputs" / "sim_verify"

    for mode in args.modes:
        train_out = train_root / mode
        eval_out = eval_root / f"{mode}.json"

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
            ],
            title=f"Train Track A {mode}",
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
                "1",
                "--flow-samples",
                "4",
                "--save-video-dir",
                str(web_dir),
                "--run-tag",
                f"trackA_{mode}",
                "--out-json",
                str(eval_out),
            ],
            title=f"Evaluate Track A {mode}",
        )

        # Rename saved videos to match dashboard naming (policy_trackA_<mode> -> trackA_policy_<mode>)
        for p in web_dir.glob(f"policy_trackA_{mode}_*.mp4"):
            target = web_dir / p.name.replace(f"policy_trackA_{mode}_", f"trackA_policy_{mode}_")
            p.replace(target)

        run_step(
            [
                py,
                str(ROOT / "scripts" / "build_trackA_dashboard.py"),
                "--train-dir",
                str(train_root),
                "--eval-dir",
                str(eval_root),
            ],
            title=f"Update Track A Dashboard ({mode})",
        )

    expert_ckpt = train_root / "rgb_event_expert" / "best.pt"
    if args.run_async and expert_ckpt.exists():
        run_step(
            [
                py,
                str(ROOT / "src" / "eval" / "evaluate_closed_loop.py"),
                "--config",
                str(CFG_PATH),
                "--ckpt",
                str(expert_ckpt),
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
                "--vlm-cache-interval",
                "4",
                "--save-video-dir",
                str(web_dir),
                "--run-tag",
                "trackA_rgb_event_expert_async4",
                "--out-json",
                str(eval_root / "rgb_event_expert_async4.json"),
            ],
            title="Evaluate Track A rgb_event_expert (Async 1/4 VLM Rate)",
        )
        for p in web_dir.glob("policy_trackA_rgb_event_expert_async4_*.mp4"):
            target = web_dir / p.name.replace(
                "policy_trackA_rgb_event_expert_async4_", "trackA_policy_rgb_event_expert_async4_"
            )
            p.replace(target)
        run_step(
            [
                py,
                str(ROOT / "scripts" / "build_trackA_dashboard.py"),
                "--train-dir",
                str(train_root),
                "--eval-dir",
                str(eval_root),
            ],
            title="Final Track A Dashboard Refresh",
        )

    print("\nTRACK A EXPERIMENTS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
