"""Orchestrate V2 5-variant EventFlowVLA training, closed-loop evaluation, policy videos, and dashboard refresh."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
    parser.add_argument("--dataset-dir", type=str, default=str(ROOT / "data" / "dynamic_grasp_v2"))
    parser.add_argument("--train-root", type=str, default=str(ROOT / "outputs" / "train_v2"))
    parser.add_argument("--eval-root", type=str, default=str(ROOT / "outputs" / "eval_v2"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--episodes-per-tier", type=int, default=20)
    parser.add_argument("--episodes-per-speed", type=int, default=12)
    parser.add_argument("--replan-steps", type=int, default=2)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["rgb_only", "rgb_history", "event_only", "rgb_event_vlm", "rgb_event_expert"],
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
            title=f"Train V2 {mode}",
        )

        run_step(
            [
                py,
                str(ROOT / "src" / "eval" / "evaluate_closed_loop.py"),
                "--ckpt",
                str(train_out / "best.pt"),
                "--episodes-per-tier",
                str(args.episodes_per_tier),
                "--episodes-per-speed",
                str(args.episodes_per_speed),
                "--replan-steps",
                str(args.replan_steps),
                "--save-video-dir",
                str(web_dir),
                "--run-tag",
                mode,
                "--out-json",
                str(eval_out),
            ],
            title=f"Evaluate V2 {mode}",
        )

        run_step(
            [
                py,
                str(ROOT / "scripts" / "update_dashboard.py"),
                "--train-dir",
                str(train_root),
                "--eval-dir",
                str(eval_root),
            ],
            title=f"Update Dashboard ({mode})",
        )

    # Bonus: Asynchronous Dual-Frequency Evaluation (VLM runs 1/4 as often, Event Expert every replan)
    expert_ckpt = train_root / "rgb_event_expert" / "best.pt"
    if expert_ckpt.exists():
        run_step(
            [
                py,
                str(ROOT / "src" / "eval" / "evaluate_closed_loop.py"),
                "--ckpt",
                str(expert_ckpt),
                "--episodes-per-tier",
                str(args.episodes_per_tier),
                "--episodes-per-speed",
                str(args.episodes_per_speed),
                "--replan-steps",
                str(args.replan_steps),
                "--vlm-cache-interval",
                "4",
                "--save-video-dir",
                str(web_dir),
                "--run-tag",
                "rgb_event_expert_async4",
                "--out-json",
                str(eval_root / "rgb_event_expert_async4.json"),
            ],
            title="Evaluate V2 rgb_event_expert (Async Dual-Frequency 1/4 VLM Rate)",
        )
        run_step(
            [
                py,
                str(ROOT / "scripts" / "update_dashboard.py"),
                "--train-dir",
                str(train_root),
                "--eval-dir",
                str(eval_root),
            ],
            title="Final Dashboard Refresh",
        )

    print("\nALL V2 EXPERIMENTS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
