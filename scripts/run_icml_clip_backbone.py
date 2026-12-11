"""ICML 2027 Cross-Backbone Generalization Suite (CLIP-ViT-B/16 vs SigLIP-B/16 on Track A, 1,200 eps).

Runs identical 20-epoch AdamW training & closed-loop evaluation using openai/clip-vit-base-patch16:
  1. CLIP + FlashVLA-Wiener (50 Hz) + Async-5 (10 Hz VLM / 50 Hz Event)
  2. CLIP + PUMA RGB+Flow (25 Hz)
  3. CLIP + RGB-Only (25 Hz)
Resumable (skips completed checkpoints / eval JSONs).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKBONE = "openai/clip-vit-base-patch16"


def run_step(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 78}\n>>> {title}\n{'=' * 78}", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["HF_HUB_OFFLINE"] = "1"
    subprocess.run(cmd, check=True, env=env)
    print(f"<<< Finished {title} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    py = sys.executable
    ds = str(ROOT / "data" / "trackA_50hz_1200")
    cfg = str(ROOT / "configs" / "sim_highspeed_50hz.yaml")
    tr_root = ROOT / "outputs" / "train_icml_clip"
    ev_root = ROOT / "outputs" / "eval_icml_clip"
    tr_root.mkdir(parents=True, exist_ok=True)
    ev_root.mkdir(parents=True, exist_ok=True)

    runs = [
        ("rgb_event_gated", "1", ["--gate-calib", "wiener"]),
        ("rgb_flow", "2", []),
        ("rgb_only", "2", []),
    ]

    for mode, replan, extra in runs:
        tr_out = tr_root / f"clip_{mode}"
        ev_out = ev_root / f"clip_{mode}.json"
        if not (tr_out / "train_summary.json").exists():
            run_step(
                [
                    py,
                    str(ROOT / "scripts/train_vla.py"),
                    "--dataset-dir",
                    ds,
                    "--mode",
                    mode,
                    "--backbone",
                    BACKBONE,
                    "--out-dir",
                    str(tr_out),
                    "--epochs",
                    "20",
                    "--batch-size",
                    "64",
                    "--chunk-size",
                    "24",
                    "--flow-steps",
                    "6",
                    "--seed",
                    "42",
                    *extra,
                ],
                title=f"Train CLIP-ViT-B/16 Track A: {mode}",
            )
        if not ev_out.exists():
            run_step(
                [
                    py,
                    str(ROOT / "src/eval/evaluate_closed_loop.py"),
                    "--config",
                    cfg,
                    "--ckpt",
                    str(tr_out / "best.pt"),
                    "--episodes-per-tier",
                    "25",
                    "--episodes-per-speed",
                    "15",
                    "--episodes-per-light",
                    "15",
                    "--replan-steps",
                    replan,
                    "--flow-samples",
                    "4",
                    "--flow-steps",
                    "6",
                    "--seed",
                    "2026",
                    "--out-json",
                    str(ev_out),
                ],
                title=f"Eval CLIP-ViT-B/16 Track A: {mode}",
            )

        # Also evaluate Async-5 (10 Hz VLM + 50 Hz Event) on CLIP FlashVLA-Wiener
        if mode == "rgb_event_gated":
            ev_async = ev_root / "clip_rgb_event_gated_async5.json"
            if not ev_async.exists():
                run_step(
                    [
                        py,
                        str(ROOT / "src/eval/evaluate_closed_loop.py"),
                        "--config",
                        cfg,
                        "--ckpt",
                        str(tr_out / "best.pt"),
                        "--episodes-per-tier",
                        "25",
                        "--episodes-per-speed",
                        "15",
                        "--episodes-per-light",
                        "15",
                        "--replan-steps",
                        "1",
                        "--vlm-cache-interval",
                        "5",
                        "--flow-samples",
                        "4",
                        "--flow-steps",
                        "6",
                        "--seed",
                        "2026",
                        "--out-json",
                        str(ev_async),
                    ],
                    title="Eval CLIP-ViT-B/16 Track A: FlashVLA-Wiener Async-5",
                )

    print("\nALL CLIP-ViT-B/16 CROSS-BACKBONE EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
