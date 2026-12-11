"""Track C (ICML 2027): Zero-Shot Mid-Episode Lighting-Shock & Strobe-HDR Interception.

Tests online step-by-step adaptation of FlashVLA-Wiener vs. Baselines under non-stationary
illumination shocks mid-trajectory (v = 0.45 m/s, 32 ms shutter blur):
  - C1_blackout_shock : 1.00x -> sudden blackout 0.04x at step 18 (t = 0.36 s)
  - C2_strobe_hdr     : alternating strobe 1.00x <-> 0.04x every 4 steps (6.25 Hz)
  - C3_dark_to_flash  : 0.04x pitch dark -> sudden 1.00x flash at step 18 (t = 0.36 s)

Also records per-step time-series traces (light_scale(t), g_rgb(t), |lag_err|(t)) for plotting.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.event_vla import EventFlowVLA, EventVLAConfig
from src.sim.dynamic_grasp_env import DynamicSemanticGraspEnv
from src.sim.optical_flow import compute_dense_optical_flow


def _light_schedule(protocol: str, step_t: int) -> float:
    if protocol == "C1_blackout_shock":
        return 1.00 if step_t < 18 else 0.04
    if protocol == "C2_strobe_hdr":
        return 1.00 if ((step_t // 4) % 2 == 0) else 0.04
    if protocol == "C3_dark_to_flash":
        return 0.04 if step_t < 18 else 1.00
    raise ValueError(f"Unknown protocol: {protocol}")


def eval_checkpoint_trackC(
    ckpt_path: Path,
    config_path: str,
    replan_steps: int,
    episodes_per_protocol: int = 25,
    seed: int = 6027,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = EventVLAConfig(**ckpt["cfg"])
    model = EventFlowVLA(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    env = DynamicSemanticGraspEnv(config_path=config_path, seed=seed)
    protocols = ["C1_blackout_shock", "C2_strobe_hdr", "C3_dark_to_flash"]
    out: Dict[str, Any] = {
        "mode": cfg.mode,
        "gate_calib_mode": getattr(cfg, "gate_calib_mode", "none"),
        "replan_steps": replan_steps,
        "protocols": {},
        "traces": {},
    }

    for p_idx, proto in enumerate(protocols):
        succ = 0
        errs: List[float] = []
        trace_ep0: List[Dict[str, float]] = []

        for ep in range(episodes_per_protocol):
            init_ls = _light_schedule(proto, 0)
            obs, _ = env.reset(
                speed=0.45,
                trajectory="linear",
                exposure_ms=32.0,
                light_scale=init_ls,
                seed=seed + p_idx * 1000 + ep,
            )
            buf_len = max(cfg.rgb_history_len, 3)
            rgb_buf: deque = deque(maxlen=buf_len)
            for _ in range(buf_len):
                rgb_buf.append(obs["rgb"])
            chunk_history: deque = deque(maxlen=4)
            recorded_err = False

            for step_t in range(env.max_steps):
                # Physically apply non-stationary lighting schedule BEFORE stepping sensors
                cur_ls = _light_schedule(proto, step_t)
                env.camera_pair.rgb_cfg.light_scale = cur_ls

                if step_t % max(1, replan_steps) == 0:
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
                rgb_buf.append(obs["rgb"])

                if ep == 0:
                    trace_ep0.append(
                        {
                            "step": step_t,
                            "time_s": float(step_t * 0.02),
                            "light_scale": float(cur_ls),
                            "g_rgb": float(model.last_rgb_gate_mean) if model.uses_reliability_gate else float("nan"),
                            "ee_z_m": float(info["ee_pos"][2]),
                            "lag_err_mm": float(info["longitudinal_err_m"] * 1000.0),
                        }
                    )

                if not recorded_err and info["ee_pos"][2] < 0.06:
                    errs.append(abs(info["longitudinal_err_m"]) * 1000.0)
                    recorded_err = True

                if term or trunc:
                    if info["target_lifted"]:
                        succ += 1
                    break

        sr = succ / episodes_per_protocol
        mean_err = float(np.mean(errs)) if errs else float("nan")
        out["protocols"][proto] = {"success_rate": sr, "abs_longitudinal_err_mm": mean_err}
        out["traces"][proto] = trace_ep0
        print(f"[{ckpt_path.parent.name:18s} | {proto:18s}] SR={100*sr:5.1f}% | |err|={mean_err:5.1f}mm", flush=True)

    env.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--out-json", type=str, default=str(ROOT / "outputs/eval_icml_trackA/trackC_light_shock.json"))
    args = parser.parse_args()

    cfg_path = str(ROOT / "configs/sim_highspeed_50hz.yaml")
    candidates = [
        ("flashvla_wiener", ROOT / "outputs/train_icml_trackA/flashvla_wiener/best.pt", 1),
        ("rgb_event_vlm", ROOT / "outputs/train_rss_trackA/rgb_event_vlm/best.pt", 1),
        ("event_only", ROOT / "outputs/train_rss_trackA/event_only/best.pt", 1),
        ("rgb_flow_25hz", ROOT / "outputs/train_rss_trackA/rgb_flow/best.pt", 2),
        ("evla_adapter_25hz", ROOT / "outputs/train_rss_trackA/evla_adapter/best.pt", 2),
        ("rgb_history_25hz", ROOT / "outputs/train_icml_trackA/rgb_history/best.pt", 2),
        ("rgb_only_25hz", ROOT / "outputs/train_rss_trackA/rgb_only/best.pt", 2),
    ]
    all_res = {}
    for name, ckpt_p, replan in candidates:
        if not ckpt_p.exists():
            print(f"[Skip] Missing {ckpt_p}")
            continue
        all_res[name] = eval_checkpoint_trackC(ckpt_p, cfg_path, replan_steps=replan, episodes_per_protocol=args.episodes)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"Saved Track C lighting-shock benchmark to {out_p}")


if __name__ == "__main__":
    main()
