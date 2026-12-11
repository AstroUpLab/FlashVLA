"""Evaluate OOD Tabletop Albedo Generalization & Gate Invariance (DarkMatte -> MidWood -> BrightWhite).

Tests whether the learned reliability gate g_rgb remains calibrated under severe tabletop
albedo shift across illumination levels [1.00x, 0.20x, 0.08x, 0.04x] with zero retraining.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.event_vla import EventFlowVLA, EventVLAConfig
from src.sim.dynamic_grasp_env import DynamicSemanticGraspEnv

TABLE_VARIANTS = {
    "DarkMatte_0.06": [0.06, 0.065, 0.075, 1.0],
    "MidWood_0.42": [0.46, 0.38, 0.28, 1.0],
    "BrightWhite_0.78": [0.78, 0.79, 0.80, 1.0],
}


def eval_ood_tabletop(
    ckpt_path: Path,
    config_path: str,
    episodes_per_cond: int = 12,
    light_levels: list[float] | None = None,
    seed: int = 4027,
) -> Dict[str, Any]:
    light_levels = light_levels or [1.00, 0.20, 0.08, 0.04]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = EventVLAConfig(**ckpt["cfg"])
    model = EventFlowVLA(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    env = DynamicSemanticGraspEnv(config_path=config_path, seed=seed)
    table_gid = env.model.geom("conveyor_table").id
    results: Dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "gate_calib_mode": getattr(cfg, "gate_calib_mode", "lum_legacy"),
        "tables": {},
    }

    for t_idx, (tname, rgba) in enumerate(TABLE_VARIANTS.items()):
        env.model.geom_rgba[table_gid] = rgba
        results["tables"][tname] = {}
        print(f"\n=== OOD Tabletop: {tname} ({results['gate_calib_mode']}) ===", flush=True)
        for l_idx, ls in enumerate(light_levels):
            succ = 0
            errs = []
            gates = []
            for ep in range(episodes_per_cond):
                obs, _ = env.reset(
                    speed=0.40,
                    trajectory="linear",
                    exposure_ms=32.0,
                    light_scale=ls,
                    seed=seed + t_idx * 10000 + l_idx * 1000 + ep,
                )
                chunk_history: deque = deque(maxlen=4)
                recorded_err = False
                for step_t in range(env.max_steps):
                    rgb_t = torch.from_numpy(obs["rgb"]).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                    ev_t = torch.from_numpy(obs["event_voxel"]).unsqueeze(0).float().to(device)
                    st_t = torch.from_numpy(obs["ee_state"]).unsqueeze(0).float().to(device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        chunk, _ = model.sample_action_chunk(rgb_t, ev_t, st_t, [obs["task"]], num_samples=4)
                    if model.uses_reliability_gate:
                        gates.append(model.last_rgb_gate_mean)
                    chunk_history.append((step_t, chunk[0].float().cpu().numpy()))
                    preds, weights = [], []
                    for age_i, (st0, ch) in enumerate(reversed(chunk_history)):
                        off = step_t - st0
                        if 0 <= off < len(ch):
                            preds.append(ch[off])
                            weights.append(np.exp(-0.65 * age_i))
                    w = np.asarray(weights, dtype=np.float64)
                    w /= w.sum()
                    act = np.sum(np.stack(preds, axis=0) * w[:, None], axis=0).astype(np.float32)
                    obs, _, term, trunc, info = env.step(act)
                    if not recorded_err and info["ee_pos"][2] < 0.06:
                        errs.append(abs(info["longitudinal_err_m"]) * 1000.0)
                        recorded_err = True
                    if term or trunc:
                        if info["target_lifted"]:
                            succ += 1
                        break
            sr = succ / episodes_per_cond
            g_mean = float(np.mean(gates)) if gates else float("nan")
            e_mean = float(np.mean(errs)) if errs else float("nan")
            results["tables"][tname][f"{ls:.2f}"] = {
                "success_rate": sr,
                "abs_longitudinal_err_mm": e_mean,
                "mean_rgb_gate": g_mean,
            }
            print(
                f"  [{tname:16s} | light={ls:.2f}x] SR={100*sr:5.1f}% | |err|={e_mean:5.1f}mm | Gate={g_mean:.3f}",
                flush=True,
            )

    env.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--config", type=str, default=str(ROOT / "configs/sim_highspeed_50hz.yaml"))
    parser.add_argument("--episodes-per-cond", type=int, default=12)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    res = eval_ood_tabletop(Path(args.ckpt), args.config, episodes_per_cond=args.episodes_per_cond)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved OOD tabletop evaluation to {out_p}")


if __name__ == "__main__":
    main()
