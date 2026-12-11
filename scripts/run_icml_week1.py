"""ICML 2027 Week-1 Suite:
  Stage 1 (Fast Zero-Train Diagnostics):
    - Async VLM Cache Interval Pareto Sweep (K = 1, 2, 5, 10, 20)
    - Control-Frequency Disentanglement (50Hz E-VLA & 50Hz PUMA vs 25Hz)
  Stage 2 (Scene-Agnostic Wiener Gate Hero + OOD Tabletop Albedo Shift):
    - Train & evaluate FlashVLA-Wiener (zero hardcoded thresholds) + Async-5
    - Compare FlashVLA-Wiener vs Lum-Legacy on OOD DarkMatte / MidWood / BrightWhite tabletops
  Stage 3 (RGB-History & Full ICML Component Ablation Table on Track A 1,200 eps):
    - rgb_history (K=3 @ 25Hz realistic AND @ 50Hz oracle-FPS!)
    - abl_causal_shortcut, abl_1bin_event, abl_fixed_wiener, abl_no_gate_calib, abl_symmetric_gate, abl_no_asym_aug
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs" / "sim_highspeed_50hz.yaml"
DS_1200 = ROOT / "data" / "trackA_50hz_1200"
TRAIN_ICML = ROOT / "outputs" / "train_icml_trackA"
EVAL_ICML = ROOT / "outputs" / "eval_icml_trackA"
TRAIN_RSS = ROOT / "outputs" / "train_rss_trackA"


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
    parser.add_argument("--stage", type=str, default="all", choices=["all", "1", "2", "3"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    EVAL_ICML.mkdir(parents=True, exist_ok=True)
    TRAIN_ICML.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # STAGE 1: Fast Zero-Training Diagnostics (~15 min total)
    # ------------------------------------------------------------------
    if args.stage in ("all", "1"):
        gated_ckpt = TRAIN_ICML / "flashvla_wiener" / "best.pt"
        if not gated_ckpt.exists():
            gated_ckpt = TRAIN_RSS / "rgb_event_gated" / "best.pt"
        for k_val in [1, 2, 5, 10, 20]:
            out_j = EVAL_ICML / f"async_pareto_K{k_val}.json"
            if out_j.exists() and not args.force:
                print(f"[Skip] Async Pareto K={k_val} exists")
                continue
            run_step(
                [
                    py,
                    str(ROOT / "src/eval/evaluate_closed_loop.py"),
                    "--config",
                    str(CFG_PATH),
                    "--ckpt",
                    str(gated_ckpt),
                    "--episodes-per-tier",
                    "25",
                    "--speed-sweep",
                    "--light-sweep",
                    "--replan-steps",
                    "1",
                    "--flow-samples",
                    "4",
                    "--flow-steps",
                    "6",
                    "--vlm-cache-interval",
                    str(k_val),
                    "--out-json",
                    str(out_j),
                ],
                title=f"ICML Stage 1: Async Pareto Sweep (K={k_val})",
            )

        # Control-frequency disentanglement: E-VLA @ 50Hz & PUMA @ 50Hz (same checkpoints, replan_steps=1)
        for base_mode in ["evla_adapter", "rgb_flow"]:
            ckpt_p = TRAIN_RSS / base_mode / "best.pt"
            out_j = EVAL_ICML / f"{base_mode}_50hz.json"
            if ckpt_p.exists() and (args.force or not out_j.exists()):
                run_step(
                    [
                        py,
                        str(ROOT / "src/eval/evaluate_closed_loop.py"),
                        "--config",
                        str(CFG_PATH),
                        "--ckpt",
                        str(ckpt_p),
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
                        "--out-json",
                        str(out_j),
                    ],
                    title=f"ICML Stage 1: Frequency Disentanglement ({base_mode} @ 50Hz)",
                )

    # ------------------------------------------------------------------
    # STAGE 2: Scene-Agnostic Wiener Gate Hero + OOD Tabletop Albedo Test
    # ------------------------------------------------------------------
    if args.stage in ("all", "2"):
        w_train = TRAIN_ICML / "flashvla_wiener"
        w_eval = EVAL_ICML / "flashvla_wiener.json"
        if args.force or not (w_train / "train_summary.json").exists():
            run_step(
                [
                    py,
                    str(ROOT / "scripts/train_vla.py"),
                    "--dataset-dir",
                    str(DS_1200),
                    "--mode",
                    "rgb_event_gated",
                    "--gate-calib",
                    "wiener",
                    "--out-dir",
                    str(w_train),
                    "--epochs",
                    str(args.epochs),
                    "--batch-size",
                    "64",
                    "--chunk-size",
                    "24",
                    "--flow-steps",
                    "6",
                ],
                title="ICML Stage 2: Train FlashVLA-Wiener (Zero-Threshold Scene-Agnostic Gate)",
            )
        if args.force or not w_eval.exists():
            run_step(
                [
                    py,
                    str(ROOT / "src/eval/evaluate_closed_loop.py"),
                    "--config",
                    str(CFG_PATH),
                    "--ckpt",
                    str(w_train / "best.pt"),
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
                    "--out-json",
                    str(w_eval),
                ],
                title="ICML Stage 2: Evaluate FlashVLA-Wiener (Track A Full)",
            )

        # Async-5 on FlashVLA-Wiener
        w_async = EVAL_ICML / "flashvla_wiener_async5.json"
        if args.force or not w_async.exists():
            run_step(
                [
                    py,
                    str(ROOT / "src/eval/evaluate_closed_loop.py"),
                    "--config",
                    str(CFG_PATH),
                    "--ckpt",
                    str(w_train / "best.pt"),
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
                    "--out-json",
                    str(w_async),
                ],
                title="ICML Stage 2: Evaluate FlashVLA-Wiener Async-5",
            )

        # OOD Tabletop Albedo Shift Comparison: Wiener (scene-agnostic) vs Legacy (hardcoded 0.118)
        for tag, ckpt_p in [
            ("wiener", w_train / "best.pt"),
            ("lum_legacy", TRAIN_RSS / "rgb_event_gated" / "best.pt"),
        ]:
            ood_j = EVAL_ICML / f"ood_tabletop_{tag}.json"
            if ckpt_p.exists() and (args.force or not ood_j.exists()):
                run_step(
                    [
                        py,
                        str(ROOT / "scripts/eval_ood_tabletop.py"),
                        "--ckpt",
                        str(ckpt_p),
                        "--config",
                        str(CFG_PATH),
                        "--episodes-per-cond",
                        "12",
                        "--out-json",
                        str(ood_j),
                    ],
                    title=f"ICML Stage 2: OOD Tabletop Albedo Shift ({tag})",
                )

    # ------------------------------------------------------------------
    # STAGE 3: RGB-History (25Hz & 50Hz) + Full Component Ablation Matrix
    # ------------------------------------------------------------------
    if args.stage in ("all", "3"):
        # 3a. RGB-History (K=3) on Track A 1,200 eps, evaluated at 25Hz (realistic) AND 50Hz (oracle-FPS)
        rh_train = TRAIN_ICML / "rgb_history"
        if args.force or not (rh_train / "train_summary.json").exists():
            run_step(
                [
                    py,
                    str(ROOT / "scripts/train_vla.py"),
                    "--dataset-dir",
                    str(DS_1200),
                    "--mode",
                    "rgb_history",
                    "--out-dir",
                    str(rh_train),
                    "--epochs",
                    str(args.epochs),
                    "--batch-size",
                    "64",
                    "--chunk-size",
                    "24",
                    "--flow-steps",
                    "6",
                ],
                title="ICML Stage 3: Train RGB-History (K=3, 1200 eps)",
            )
        for hz_tag, replan in [("25hz", "2"), ("50hz", "1")]:
            rh_eval = EVAL_ICML / f"rgb_history_{hz_tag}.json"
            if args.force or not rh_eval.exists():
                run_step(
                    [
                        py,
                        str(ROOT / "src/eval/evaluate_closed_loop.py"),
                        "--config",
                        str(CFG_PATH),
                        "--ckpt",
                        str(rh_train / "best.pt"),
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
                        "--out-json",
                        str(rh_eval),
                    ],
                    title=f"ICML Stage 3: Evaluate RGB-History ({hz_tag})",
                )

        # 3b. Component Ablations (all trained identically on 1,200 eps, 20 epochs)
        ablations = [
            ("abl_causal_shortcut", ["--gate-calib", "wiener", "--causal-shortcut-ablation"]),
            ("abl_1bin_event", ["--gate-calib", "wiener", "--collapse-event-bins"]),
            ("abl_fixed_wiener", ["--gate-calib", "fixed_wiener"]),
            ("abl_no_gate_calib", ["--gate-calib", "none"]),
            ("abl_symmetric_gate", ["--gate-calib", "wiener", "--symmetric-gate"]),
            ("abl_no_asym_aug", ["--gate-calib", "wiener", "--no-asym-rgb-aug"]),
        ]
        for abl_name, extra_flags in ablations:
            a_train = TRAIN_ICML / abl_name
            a_eval = EVAL_ICML / f"{abl_name}.json"
            if args.force or not (a_train / "train_summary.json").exists():
                run_step(
                    [
                        py,
                        str(ROOT / "scripts/train_vla.py"),
                        "--dataset-dir",
                        str(DS_1200),
                        "--mode",
                        "rgb_event_gated",
                        "--out-dir",
                        str(a_train),
                        "--epochs",
                        str(args.epochs),
                        "--batch-size",
                        "64",
                        "--chunk-size",
                        "24",
                        "--flow-steps",
                        "6",
                        *extra_flags,
                    ],
                    title=f"ICML Stage 3 Ablation Train: {abl_name}",
                )
            if args.force or not a_eval.exists():
                run_step(
                    [
                        py,
                        str(ROOT / "src/eval/evaluate_closed_loop.py"),
                        "--config",
                        str(CFG_PATH),
                        "--ckpt",
                        str(a_train / "best.pt"),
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
                        "--out-json",
                        str(a_eval),
                    ],
                    title=f"ICML Stage 3 Ablation Eval: {abl_name}",
                )

    print("\nALL REQUESTED ICML WEEK-1 EXPERIMENTS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
