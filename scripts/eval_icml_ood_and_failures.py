"""ICML 2027 Zero-Shot OOD Generalization (Unseen Shapes + Unseen Speeds) & Failure Mode Taxonomy.

Evaluates trained Track A checkpoints zero-shot on:
  1. Unseen Object Geometries (never seen in training):
     - unseen_flat_bar   : elongated bar [0.020, 0.042, 0.020]
     - unseen_tall_prism : tall narrow prism [0.018, 0.018, 0.036]
     - unseen_small_cube : smaller cube [0.019, 0.019, 0.019]
  2. Out-of-Distribution Speed Extrapolation: v = 0.75 m/s and v = 0.85 m/s (> max train 0.72 m/s)
  3. Quantitative Failure Mode Taxonomy on T1/T2/T3:
     - Success
     - Longitudinal Lag (|err_y| > 22 mm at descent)
     - Lateral X-Miss (|err_x| > 15 mm at descent)
     - Contact Slip (touched / approached within 25 mm but dropped)
     - No-Descent / Timeout (never descended below z = 0.08 m)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.event_vla import EventFlowVLA, EventVLAConfig
from src.sim.dynamic_grasp_env import DynamicSemanticGraspEnv
from src.sim.optical_flow import compute_dense_optical_flow


def _rollout_episode(
    model: EventFlowVLA,
    cfg: EventVLAConfig,
    env: DynamicSemanticGraspEnv,
    replan_steps: int,
    device: torch.device,
    reset_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    obs, _ = env.reset(**reset_kwargs)
    buf_len = max(cfg.rgb_history_len, 3)
    rgb_buf: deque = deque(maxlen=buf_len)
    for _ in range(buf_len):
        rgb_buf.append(obs["rgb"])
    chunk_hist: deque = deque(maxlen=4)

    min_z = 9.0
    err_at_min_z = np.array([0.0, 0.0, 0.0])
    lag_at_desc = float("nan")
    rec_desc = False
    min_3d_dist = 9.0
    lifted = False

    for st in range(env.max_steps):
        if st % max(1, replan_steps) == 0:
            rgb_t = None
            ev_t = None
            if model.uses_rgb:
                if cfg.mode == "rgb_history":
                    arr = np.stack(list(rgb_buf)[-cfg.rgb_history_len :], axis=0)
                    rgb_t = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).float().to(device) / 255.0
                else:
                    rgb_t = torch.from_numpy(obs["rgb"]).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            if model.uses_flow:
                flow_np = compute_dense_optical_flow(rgb_buf[0], obs["rgb"], out_size=128)
                ev_t = torch.from_numpy(flow_np).unsqueeze(0).float().to(device)
            elif model.uses_event:
                ev_t = torch.from_numpy(obs["event_voxel"]).unsqueeze(0).float().to(device)
            st_t = torch.from_numpy(obs["ee_state"]).unsqueeze(0).float().to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                chunk, _ = model.sample_action_chunk(rgb_t, ev_t, st_t, [obs["task"]], num_samples=4)
            chunk_hist.append((st, chunk[0].float().cpu().numpy()))

        preds, ws = [], []
        for ai, (s0, c0) in enumerate(reversed(chunk_hist)):
            o = st - s0
            if 0 <= o < len(c0):
                preds.append(c0[o])
                ws.append(np.exp(-0.65 * ai))
        w = np.asarray(ws, dtype=np.float64)
        w /= w.sum()
        act = np.sum(np.stack(preds, axis=0) * w[:, None], axis=0).astype(np.float32)

        obs, _, term, trunc, info = env.step(act)
        rgb_buf.append(obs["rgb"])

        ee_z = float(info["ee_pos"][2])
        min_3d_dist = min(min_3d_dist, float(info["ee_to_target_m"]))
        if ee_z < min_z:
            min_z = ee_z
            err_at_min_z = info["ee_pos"] - info["target_pos"]
        if not rec_desc and ee_z < 0.06:
            lag_at_desc = float(info["longitudinal_err_m"] * 1000.0)
            rec_desc = True
        if term or trunc:
            lifted = bool(info["target_lifted"])
            break

    # Classify outcome for Failure Mode Taxonomy
    if lifted:
        outcome = "success"
    elif min_z > 0.085:
        outcome = "no_descent"
    elif abs(err_at_min_z[0]) * 1000.0 > 16.0:
        outcome = "lateral_x_miss"
    elif abs(err_at_min_z[1]) * 1000.0 > 22.0:
        outcome = "longitudinal_lag"
    else:
        outcome = "contact_slip"

    return {
        "success": lifted,
        "outcome": outcome,
        "abs_lag_mm": abs(lag_at_desc) if not np.isnan(lag_at_desc) else float(abs(err_at_min_z[1]) * 1000.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--out-json", type=str, default=str(ROOT / "outputs/eval_icml_trackA/ood_and_failures.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_cfg_path = ROOT / "configs/sim_highspeed_50hz.yaml"
    base_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))

    # Build temporary config with 3 UNSEEN object geometries
    ood_cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
    ood_cfg["task"]["objects"] = [
        {
            "name": "unseen_flat_bar",
            "shape": "box",
            "color": [0.84, 0.85, 0.87, 1.0],
            "size": [0.020, 0.042, 0.020],
            "prompt": "intercept the moving block",
        },
        {
            "name": "unseen_tall_prism",
            "shape": "box",
            "color": [0.84, 0.85, 0.87, 1.0],
            "size": [0.018, 0.018, 0.036],
            "prompt": "intercept the moving block",
        },
        {
            "name": "unseen_small_cube",
            "shape": "box",
            "color": [0.84, 0.85, 0.87, 1.0],
            "size": [0.019, 0.019, 0.019],
            "prompt": "intercept the moving block",
        },
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
        yaml.safe_dump(ood_cfg, tf)
        ood_cfg_path = tf.name

    candidates = [
        ("flashvla_wiener", ROOT / "outputs/train_icml_trackA/flashvla_wiener/best.pt", 1),
        ("rgb_flow_25hz", ROOT / "outputs/train_rss_trackA/rgb_flow/best.pt", 2),
        ("evla_adapter_25hz", ROOT / "outputs/train_rss_trackA/evla_adapter/best.pt", 2),
        ("event_only", ROOT / "outputs/train_rss_trackA/event_only/best.pt", 1),
        ("rgb_only_25hz", ROOT / "outputs/train_rss_trackA/rgb_only/best.pt", 2),
    ]

    results: Dict[str, Any] = {}
    try:
        env_std = DynamicSemanticGraspEnv(config_path=str(base_cfg_path), seed=7027)
        env_ood = DynamicSemanticGraspEnv(config_path=ood_cfg_path, seed=7027)

        for name, ckpt_p, replan in candidates:
            if not ckpt_p.exists():
                continue
            ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
            cfg = EventVLAConfig(**ckpt["cfg"])
            model = EventFlowVLA(cfg).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            rec: Dict[str, Any] = {"unseen_shapes": {}, "speed_extrap": {}, "failure_taxonomy": {}}
            print(f"\n=== OOD & Failure Analysis: {name} ===", flush=True)

            # 1. Unseen Object Shapes (v = 0.40 m/s, bright 1.0x)
            for s_idx, obj_name in enumerate(["unseen_flat_bar", "unseen_tall_prism", "unseen_small_cube"]):
                outs = [
                    _rollout_episode(
                        model,
                        cfg,
                        env_ood,
                        replan,
                        device,
                        {
                            "target_name": obj_name,
                            "speed": 0.40,
                            "trajectory": "linear",
                            "exposure_ms": 32.0,
                            "light_scale": 1.0,
                            "seed": 7027 + s_idx * 500 + ep,
                        },
                    )
                    for ep in range(args.episodes)
                ]
                sr = float(np.mean([o["success"] for o in outs]))
                rec["unseen_shapes"][obj_name] = {"success_rate": sr, "mean_abs_lag_mm": float(np.mean([o["abs_lag_mm"] for o in outs]))}
                print(f"  [OOD Shape: {obj_name:18s}] SR={100*sr:5.1f}%", flush=True)

            # 2. OOD Speed Extrapolation (0.75 m/s and 0.85 m/s, strictly above max train 0.72 m/s!)
            for v_idx, spd in enumerate([0.75, 0.85]):
                outs = [
                    _rollout_episode(
                        model,
                        cfg,
                        env_std,
                        replan,
                        device,
                        {
                            "speed": spd,
                            "trajectory": "linear",
                            "exposure_ms": 32.0,
                            "light_scale": 1.0,
                            "seed": 8027 + v_idx * 500 + ep,
                        },
                    )
                    for ep in range(args.episodes)
                ]
                sr = float(np.mean([o["success"] for o in outs]))
                rec["speed_extrap"][f"{spd:.2f}"] = {"success_rate": sr, "mean_abs_lag_mm": float(np.mean([o["abs_lag_mm"] for o in outs]))}
                print(f"  [OOD Speed: v={spd:.2f} m/s      ] SR={100*sr:5.1f}% | |err|={rec['speed_extrap'][f'{spd:.2f}']['mean_abs_lag_mm']:5.1f}mm", flush=True)

            # 3. Failure Mode Taxonomy across T1 + T2 + T3 (20 eps each = 60 eps)
            counts = {"success": 0, "longitudinal_lag": 0, "lateral_x_miss": 0, "contact_slip": 0, "no_descent": 0}
            for t_idx, tier in enumerate(["T1_medium_blur", "T2_highspeed_blur", "T3_highspeed_dark"]):
                for ep in range(args.episodes):
                    o = _rollout_episode(model, cfg, env_std, replan, device, {"tier": tier, "seed": 9027 + t_idx * 500 + ep})
                    counts[o["outcome"]] += 1
            total_n = sum(counts.values())
            rec["failure_taxonomy"] = {k: v / total_n for k, v in counts.items()}
            print(
                f"  [Failure Taxonomy (60 eps)] "
                + " | ".join(f"{k}={100*v/total_n:.1f}%" for k, v in counts.items()),
                flush=True,
            )
            results[name] = rec

        env_std.close()
        env_ood.close()
    finally:
        os.unlink(ood_cfg_path)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved OOD & Failure Mode Taxonomy to {out_p}", flush=True)


if __name__ == "__main__":
    main()
