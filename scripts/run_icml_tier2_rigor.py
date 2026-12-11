"""ICML 2027 Tier-2 Rigor & Reviewer-Defense Suite (Fully Resumable).

Runs all 4 high-impact reviewer-defense experiments in strict priority order:
  Job 1 (4A): Pure Proprioceptive Shortcut Ablation (AdaLN+ee_vel+no-drop, ABSOLUTE actions)
  Job 2 (4B): Pure Relative-Actions Ablation (relative actions, shortcut-free AdaLN/4D/dropout)
  Job 3 (5) : Fair RGB Degradation Augmentation Control on No-Gate Fusion (rgb_event_vlm)
  Job 4 (6) : Track B (Motion-Semantic VLA) retrained with FlashVLA-Wiener (+ Async-5)
  Job 5 (7) : Fixed RGB-History (K=3, stride=2 -> 3 distinct 25 Hz frames) @ 25 Hz & 50 Hz

All checkpoints save to outputs/train_icml_tier2/ and eval JSONs to outputs/eval_icml_tier2/.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG_A = ROOT / "configs" / "sim_highspeed_50hz.yaml"
DS_A = ROOT / "data" / "trackA_50hz_1200"
CFG_B = ROOT / "configs" / "sim_trackB_motion_vla.yaml"
DS_B = ROOT / "data" / "trackB_50hz_800"
TRAIN_OUT = ROOT / "outputs" / "train_icml_tier2"
EVAL_OUT = ROOT / "outputs" / "eval_icml_tier2"


def run_step(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 78}\n>>> {title}\n{'=' * 78}", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("HF_HUB_OFFLINE", "1")
    subprocess.run(cmd, check=True, env=env)
    print(f"<<< Finished {title} in {(time.time() - t0) / 60.0:.1f} min", flush=True)


def train_and_eval_trackA(
    py: str,
    tag: str,
    mode: str,
    extra_train_flags: list[str],
    eval_replan_list: list[tuple[str, int]],
    epochs: int = 20,
    seed: int = 42,
    force: bool = False,
) -> None:
    tr_dir = TRAIN_OUT / tag
    if force or not (tr_dir / "train_summary.json").exists():
        run_step(
            [
                py,
                str(ROOT / "scripts" / "train_vla.py"),
                "--dataset-dir",
                str(DS_A),
                "--mode",
                mode,
                "--out-dir",
                str(tr_dir),
                "--epochs",
                str(epochs),
                "--batch-size",
                "64",
                "--chunk-size",
                "24",
                "--flow-steps",
                "6",
                "--seed",
                str(seed),
                *extra_train_flags,
            ],
            title=f"Train Tier-2 Track A: {tag} ({mode})",
        )
    else:
        print(f"[Skip] Training done for {tag}", flush=True)

    for suffix, replan in eval_replan_list:
        ev_json = EVAL_OUT / f"{tag}{suffix}.json"
        if force or not ev_json.exists():
            run_step(
                [
                    py,
                    str(ROOT / "src" / "eval" / "evaluate_closed_loop.py"),
                    "--config",
                    str(CFG_A),
                    "--ckpt",
                    str(tr_dir / "best.pt"),
                    "--episodes-per-tier",
                    "25",
                    "--episodes-per-speed",
                    "15",
                    "--episodes-per-light",
                    "15",
                    "--replan-steps",
                    str(replan),
                    "--flow-samples",
                    "4",
                    "--flow-steps",
                    "6",
                    "--seed",
                    "2026",
                    "--out-json",
                    str(ev_json),
                ],
                title=f"Eval Tier-2 Track A: {tag}{suffix} (replan={replan})",
            )
        else:
            print(f"[Skip] Eval done for {tag}{suffix}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    TRAIN_OUT.mkdir(parents=True, exist_ok=True)
    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # Job 1 (4A): Pure Proprioceptive Shortcut (AdaLN + ee_vel + no drop/noise, ABSOLUTE actions)
    train_and_eval_trackA(
        py=py,
        tag="abl_pure_state_shortcut",
        mode="rgb_event_gated",
        extra_train_flags=["--gate-calib", "wiener", "--adaln-state-shortcut"],
        eval_replan_list=[("", 1)],
        epochs=args.epochs,
        force=args.force,
    )

    # Job 2 (4B): Pure Relative Actions (shortcut-free AdaLN / 4D state / 50% dropout preserved)
    train_and_eval_trackA(
        py=py,
        tag="abl_relative_actions_only",
        mode="rgb_event_gated",
        extra_train_flags=["--gate-calib", "wiener", "--relative-actions-only"],
        eval_replan_list=[("", 1)],
        epochs=args.epochs,
        force=args.force,
    )

    # Job 3 (5): Fair RGB Degradation Augmentation on No-Gate Fusion (rgb_event_vlm)
    train_and_eval_trackA(
        py=py,
        tag="rgb_event_vlm_fair_aug",
        mode="rgb_event_vlm",
        extra_train_flags=["--baseline-rgb-aug"],
        eval_replan_list=[("", 1)],
        epochs=args.epochs,
        force=args.force,
    )

    # Job 4 (6): Track B Motion-Semantic VLA with FlashVLA-Wiener (+ Async-5)
    tr_B = TRAIN_OUT / "trackB_flashvla_wiener"
    if args.force or not (tr_B / "train_summary.json").exists():
        run_step(
            [
                py,
                str(ROOT / "scripts" / "train_vla.py"),
                "--dataset-dir",
                str(DS_B),
                "--mode",
                "rgb_event_gated",
                "--gate-calib",
                "wiener",
                "--out-dir",
                str(tr_B),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                "64",
                "--chunk-size",
                "24",
                "--flow-steps",
                "6",
                "--seed",
                "42",
            ],
            title="Train Tier-2 Track B: FlashVLA-Wiener (800 eps)",
        )
    else:
        print("[Skip] Training done for trackB_flashvla_wiener", flush=True)

    for suffix, cache_k in [("", 1), ("_async5", 5)]:
        ev_B = EVAL_OUT / f"trackB_flashvla_wiener{suffix}.json"
        if args.force or not ev_B.exists():
            run_step(
                [
                    py,
                    str(ROOT / "src" / "eval" / "evaluate_closed_loop.py"),
                    "--config",
                    str(CFG_B),
                    "--ckpt",
                    str(tr_B / "best.pt"),
                    "--episodes-per-tier",
                    "30",
                    "--speed-sweep",
                    "--light-sweep",
                    "--replan-steps",
                    "1",
                    "--flow-samples",
                    "4",
                    "--flow-steps",
                    "6",
                    "--vlm-cache-interval",
                    str(cache_k),
                    "--seed",
                    "2026",
                    "--out-json",
                    str(ev_B),
                ],
                title=f"Eval Tier-2 Track B: FlashVLA-Wiener{suffix} (K={cache_k})",
            )
        else:
            print(f"[Skip] Eval done for trackB_flashvla_wiener{suffix}", flush=True)

    # Job 5 (7): Fixed RGB-History (K=3, stride=2 -> 3 distinct 25 Hz frames) @ 25 Hz & 50 Hz
    train_and_eval_trackA(
        py=py,
        tag="rgb_history_stride2",
        mode="rgb_history",
        extra_train_flags=["--rgb-history-len", "3", "--rgb-history-stride", "2"],
        eval_replan_list=[("_25hz", 2), ("_50hz", 1)],
        epochs=args.epochs,
        force=args.force,
    )

    print(
        f"\nALL ICML TIER-2 RIGOR EXPERIMENTS COMPLETED IN {(time.time() - t_all) / 60.0:.1f} MIN!",
        flush=True,
    )


if __name__ == "__main__":
    main()
