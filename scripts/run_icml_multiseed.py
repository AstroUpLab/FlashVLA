"""ICML 2027 Multi-Seed Statistical Rigor Suite (seeds 123 & 2027 -> combined with seed 42 = 3 seeds mean +/- std).

Covers:
  - Track A (1,200 eps): FlashVLA-Wiener, PUMA (rgb_flow), E-VLA (evla_adapter), Event-Only, RGB-Only
  - Track D (800 eps 3D Gravity Ramp): FlashVLA-Wiener, Event-Only, E-VLA, PUMA
All runs are resumable (skip-if-done) and save cleanly under outputs/train_icml_seeds & outputs/eval_icml_seeds.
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
    print(f"<<< Finished {title} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 2027])
    parser.add_argument("--tracks", nargs="+", default=["A", "D"], choices=["A", "D"])
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    py = sys.executable
    tr_root = ROOT / "outputs" / "train_icml_seeds"
    ev_root = ROOT / "outputs" / "eval_icml_seeds"
    tr_root.mkdir(parents=True, exist_ok=True)
    ev_root.mkdir(parents=True, exist_ok=True)

    # Track A multi-seed core comparisons
    if "A" in args.tracks:
        ds_A = str(ROOT / "data" / "trackA_50hz_1200")
        cfg_A = str(ROOT / "configs" / "sim_highspeed_50hz.yaml")
        modes_A = ["rgb_event_gated", "rgb_flow", "evla_adapter", "event_only", "rgb_only"]
        for seed in args.seeds:
            for mode in modes_A:
                tag = f"trackA_{mode}_s{seed}"
                tr_out = tr_root / tag
                ev_out = ev_root / f"{tag}.json"
                replan = "2" if mode in ("rgb_only", "rgb_flow", "evla_adapter") else "1"
                extra = ["--gate-calib", "wiener"] if mode == "rgb_event_gated" else []
                if not (tr_out / "train_summary.json").exists():
                    run_step(
                        [
                            py,
                            str(ROOT / "scripts/train_vla.py"),
                            "--dataset-dir",
                            ds_A,
                            "--mode",
                            mode,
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
                            *extra,
                        ],
                        title=f"Multi-Seed Train Track A: {mode} (seed={seed})",
                    )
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
                            replan,
                            "--flow-samples",
                            "4",
                            "--flow-steps",
                            "6",
                            "--seed",
                            str(2026 + seed),
                            "--out-json",
                            str(ev_out),
                        ],
                        title=f"Multi-Seed Eval Track A: {mode} (seed={seed})",
                    )

    # Track D multi-seed core comparisons
    if "D" in args.tracks:
        ds_D = str(ROOT / "data" / "trackD_3d_ramp_800")
        cfg_D = str(ROOT / "configs" / "sim_trackD_3d_ramp.yaml")
        modes_D = ["rgb_event_gated", "event_only", "evla_adapter", "rgb_flow"]
        for seed in args.seeds:
            for mode in modes_D:
                tag = f"trackD_{mode}_s{seed}"
                tr_out = tr_root / tag
                ev_out = ev_root / f"{tag}.json"
                replan = "2" if mode in ("rgb_only", "rgb_flow", "evla_adapter") else "1"
                extra = ["--gate-calib", "wiener"] if mode == "rgb_event_gated" else []
                if not (tr_out / "train_summary.json").exists():
                    run_step(
                        [
                            py,
                            str(ROOT / "scripts/train_vla.py"),
                            "--dataset-dir",
                            ds_D,
                            "--mode",
                            mode,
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
                            *extra,
                        ],
                        title=f"Multi-Seed Train Track D: {mode} (seed={seed})",
                    )
                if not ev_out.exists():
                    run_step(
                        [
                            py,
                            str(ROOT / "src/eval/evaluate_closed_loop.py"),
                            "--config",
                            cfg_D,
                            "--ckpt",
                            str(tr_out / "best.pt"),
                            "--episodes-per-tier",
                            "30",
                            "--speed-sweep",
                            "--light-sweep",
                            "--replan-steps",
                            replan,
                            "--flow-samples",
                            "4",
                            "--flow-steps",
                            "6",
                            "--seed",
                            str(2026 + seed),
                            "--out-json",
                            str(ev_out),
                        ],
                        title=f"Multi-Seed Eval Track D: {mode} (seed={seed})",
                    )

    print("\nALL ICML MULTI-SEED STATISTICAL RUNS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
