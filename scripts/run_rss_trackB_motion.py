"""Orchestrate RSS 2027 Track B (Motion-Semantic Multi-Object VLA, 800 eps, 50 Hz) experiments."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs" / "sim_trackB_motion_vla.yaml"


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
    parser.add_argument("--dataset-dir", type=str, default=str(ROOT / "data" / "trackB_50hz_800"))
    parser.add_argument("--train-root", type=str, default=str(ROOT / "outputs" / "train_rss_trackB"))
    parser.add_argument("--eval-root", type=str, default=str(ROOT / "outputs" / "eval_rss_trackB"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=24)
    parser.add_argument("--flow-steps", type=int, default=6)
    parser.add_argument("--episodes-per-tier", type=int, default=30)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[
            "rgb_event_gated",
            "rgb_only",
            "rgb_flow",
            "evla_adapter",
            "event_only",
        ],
    )
    args = parser.parse_args()

    py = sys.executable
    train_root = Path(args.train_root)
    eval_root = Path(args.eval_root)
    web_dir = ROOT / "outputs" / "sim_verify"

    for mode in args.modes:
        train_out = train_root / mode
        eval_out = eval_root / f"{mode}.json"
        replan_steps = 2 if mode in ("rgb_only", "rgb_history", "rgb_flow", "evla_adapter") else 1

        if args.force or not (train_out / "train_summary.json").exists():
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
                title=f"Train RSS Track B Motion-VLA (800 eps) {mode}",
            )
        else:
            print(f"[Skip] Training already complete for {mode}: {train_out}", flush=True)

        if args.force or not eval_out.exists():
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
                    "--speed-sweep",
                    "--light-sweep",
                    "--replan-steps",
                    str(replan_steps),
                    "--flow-samples",
                    "4",
                    "--flow-steps",
                    str(args.flow_steps),
                    "--save-video-dir",
                    str(web_dir),
                    "--run-tag",
                    f"rssB_{mode}",
                    "--out-json",
                    str(eval_out),
                ],
                title=f"Evaluate RSS Track B Motion-VLA {mode} (replan_steps={replan_steps})",
            )
        else:
            print(f"[Skip] Evaluation already complete for {mode}: {eval_out}", flush=True)

    gated_ckpt = train_root / "rgb_event_gated" / "best.pt"
    async_out = eval_root / "rgb_event_gated_async5.json"
    if gated_ckpt.exists() and (args.force or not async_out.exists()):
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
                "--speed-sweep",
                "--light-sweep",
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
                "rssB_rgb_event_gated_async5",
                "--out-json",
                str(async_out),
            ],
            title="Evaluate RSS Track B rgb_event_gated Async-5 (10Hz VLM + 50Hz Event)",
        )

    print("\nALL RSS TRACK B (MOTION-SEMANTIC VLA) EXPERIMENTS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
