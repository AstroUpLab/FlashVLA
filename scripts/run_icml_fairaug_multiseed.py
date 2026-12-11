"""ICML 2027 Multi-Seed Fair-Augmentation Control (seeds 123 & 2027 -> combined with seed 42 = 3 seeds).

Trains and evaluates No-Gate Fusion (rgb_event_vlm) with the EXACT same Asymmetric RGB Degradation
Augmentation (--baseline-rgb-aug) as FlashVLA-Wiener across seeds {123, 2027} under identical
20-epoch AdamW budgets and evaluation seeds (2026 + seed) matching scripts/run_icml_multiseed.py.
"""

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
    print(f"<<< Finished {title} in {(time.time() - t0) / 60.0:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 2027])
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    py = sys.executable
    ds_A = str(ROOT / "data" / "trackA_50hz_1200")
    cfg_A = str(ROOT / "configs" / "sim_highspeed_50hz.yaml")
    tr_root = ROOT / "outputs" / "train_icml_seeds"
    ev_root = ROOT / "outputs" / "eval_icml_seeds"
    tr_root.mkdir(parents=True, exist_ok=True)
    ev_root.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    for seed in args.seeds:
        tag = f"trackA_rgb_event_vlm_fair_aug_s{seed}"
        tr_out = tr_root / tag
        ev_out = ev_root / f"{tag}.json"

        if not (tr_out / "train_summary.json").exists():
            run_step(
                [
                    py,
                    str(ROOT / "scripts/train_vla.py"),
                    "--dataset-dir",
                    ds_A,
                    "--mode",
                    "rgb_event_vlm",
                    "--baseline-rgb-aug",
                    "--out-dir",
                    str(tr_out),
                    "--epochs",
                    str(args.epochs),
                    "--batch-size",
                    "64",
                    "--chunk-size",
                    "24",
                    "--flow-steps",
                    "6",
                    "--seed",
                    str(seed),
                ],
                title=f"Multi-Seed Train Track A: No-Gate + FairAug (seed={seed})",
            )
        else:
            print(f"[Skip] Training complete: {tr_out}", flush=True)

        if not ev_out.exists():
            run_step(
                [
                    py,
                    str(ROOT / "src/eval/evaluate_closed_loop.py"),
                    "--config",
                    cfg_A,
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
                    "--flow-samples",
                    "4",
                    "--flow-steps",
                    "6",
                    "--seed",
                    str(2026 + seed),
                    "--out-json",
                    str(ev_out),
                ],
                title=f"Multi-Seed Eval Track A: No-Gate + FairAug (seed={seed})",
            )
        else:
            print(f"[Skip] Eval complete: {ev_out}", flush=True)

    print(
        f"\nALL FAIR-AUG MULTI-SEED RUNS COMPLETED IN {(time.time() - t_all) / 60.0:.1f} MIN!",
        flush=True,
    )


if __name__ == "__main__":
    main()
