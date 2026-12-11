"""Evaluate Track C (Zero-Shot Lighting Shocks) with TG-CMR variants on FlashVLA-Wiener.

Evaluates and saves both:
  - flashvla_wiener_tgcmr       : Stale-Voxel Hold TG-CMR (replaces flooded voxel with last clean voxel)
  - flashvla_wiener_tgcmr_glide : Action-Chunk Glide TG-CMR (skips flooded 20 ms replan and glides
                                  along the buffered 480 ms action chunk)

Detects global common-mode illumination floods via:
    f_max = max_{b in 0..9} mean(E_t[b] > 0.20) > 0.20
(and logs global polarity coherence for physical diagnostics).
"""

from __future__ import annotations

import json
import os
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_trackC_light_shock import _light_schedule
from src.models.event_vla import EventFlowVLA, EventVLAConfig
from src.sim.dynamic_grasp_env import DynamicSemanticGraspEnv

VOXEL_ACTIVE_THRESH = 0.20
FLOOD_FRAC_THRESH = 0.20


def run_tgcmr_variant(
    model: EventFlowVLA,
    env: DynamicSemanticGraspEnv,
    device: torch.device,
    strategy: str,
    episodes: int = 25,
    seed: int = 6027,
) -> Dict[str, Any]:
    """Run 25-ep Track C benchmark for either 'stale_voxel' or 'chunk_glide' TG-CMR."""
    assert strategy in ("stale_voxel", "chunk_glide")
    res: Dict[str, Any] = {
        "mode": f"flashvla_wiener_tgcmr_{strategy}",
        "strategy": strategy,
        "voxel_active_thresh": VOXEL_ACTIVE_THRESH,
        "flood_frac_thresh": FLOOD_FRAC_THRESH,
        "protocols": {},
        "traces": {},
    }

    for p_idx, proto in enumerate(["C1_blackout_shock", "C2_strobe_hdr", "C3_dark_to_flash"]):
        succ = 0
        errs = []
        trace0 = []
        held_cnt = 0
        coh_on_shock = []

        for ep in range(episodes):
            obs, _ = env.reset(
                speed=0.45,
                trajectory="linear",
                exposure_ms=32.0,
                light_scale=_light_schedule(proto, 0),
                seed=seed + p_idx * 1000 + ep,
            )
            ch_hist: deque = deque(maxlen=4)
            last_clean_ev = obs["event_voxel"].copy()
            rec_err = False

            for st in range(env.max_steps):
                cur_ls = _light_schedule(proto, st)
                env.camera_pair.rgb_cfg.light_scale = cur_ls

                ev_np = obs["event_voxel"]
                maf = max(float((ev_np[c] > VOXEL_ACTIVE_THRESH).mean()) for c in range(ev_np.shape[0]))
                is_shock = maf > FLOOD_FRAC_THRESH

                if is_shock:
                    n_bins = ev_np.shape[0] // 2
                    pos_act = float((ev_np[:n_bins] > VOXEL_ACTIVE_THRESH).sum())
                    neg_act = float((ev_np[n_bins:] > VOXEL_ACTIVE_THRESH).sum())
                    coh_on_shock.append(abs(pos_act - neg_act) / (pos_act + neg_act + 1e-6))

                if strategy == "chunk_glide" and is_shock and len(ch_hist) > 0:
                    held_cnt += 1
                    # Glide along existing buffered 480 ms action chunks; skip flooded 20 ms replan
                else:
                    if is_shock:
                        held_cnt += 1
                        ev_use = last_clean_ev
                    else:
                        ev_use = ev_np
                        last_clean_ev = ev_np.copy()

                    rgb_t = torch.from_numpy(obs["rgb"]).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                    ev_t = torch.from_numpy(ev_use).unsqueeze(0).float().to(device)
                    st_t = torch.from_numpy(obs["ee_state"]).unsqueeze(0).float().to(device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        chunk, _ = model.sample_action_chunk(rgb_t, ev_t, st_t, [obs["task"]], num_samples=4)
                    ch_hist.append((st, chunk[0].float().cpu().numpy()))

                preds, ws = [], []
                for ai, (s0, c0) in enumerate(reversed(ch_hist)):
                    o = st - s0
                    if 0 <= o < len(c0):
                        preds.append(c0[o])
                        ws.append(np.exp(-0.65 * ai))
                w = np.asarray(ws, dtype=np.float64)
                w /= w.sum()
                act = np.sum(np.stack(preds, 0) * w[:, None], 0).astype(np.float32)

                obs, _, term, trunc, info = env.step(act)
                if ep == 0:
                    trace0.append(
                        {
                            "step": st,
                            "time_s": float(st * 0.02),
                            "light_scale": float(cur_ls),
                            "g_rgb": float(model.last_rgb_gate_mean),
                            "shock": int(is_shock),
                            "ee_z_m": float(info["ee_pos"][2]),
                            "lag_err_mm": float(info["longitudinal_err_m"] * 1000.0),
                        }
                    )
                if not rec_err and info["ee_pos"][2] < 0.06:
                    errs.append(abs(info["longitudinal_err_m"]) * 1000.0)
                    rec_err = True
                if term or trunc:
                    if info["target_lifted"]:
                        succ += 1
                    break

        sr = succ / float(episodes)
        mean_err = float(np.mean(errs)) if errs else float("nan")
        mean_coh = float(np.mean(coh_on_shock)) if coh_on_shock else float("nan")
        res["protocols"][proto] = {
            "success_rate": sr,
            "abs_longitudinal_err_mm": mean_err,
            "shocks_triggered": held_cnt,
            "mean_shock_polarity_coherence": mean_coh,
        }
        res["traces"][proto] = trace0
        print(
            f"[FlashVLA-Wiener + TG-CMR ({strategy:11s}) | {proto:18s}] "
            f"SR={100*sr:5.1f}% ({succ}/{episodes}) | |err|={mean_err:5.1f}mm | "
            f"shocks={held_cnt:4d} | pol_coh={mean_coh:.3f}",
            flush=True,
        )

    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ROOT / "outputs/train_icml_trackA/flashvla_wiener/best.pt", map_location=device, weights_only=False)
    model = EventFlowVLA(EventVLAConfig(**ckpt["cfg"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    env = DynamicSemanticGraspEnv(config_path=str(ROOT / "configs/sim_highspeed_50hz.yaml"), seed=6027)
    res_stale = run_tgcmr_variant(model, env, device, strategy="stale_voxel", episodes=25, seed=6027)
    res_glide = run_tgcmr_variant(model, env, device, strategy="chunk_glide", episodes=25, seed=6027)
    env.close()

    out_p = ROOT / "outputs/eval_icml_trackA/trackC_light_shock.json"
    all_d = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    all_d["flashvla_wiener_tgcmr"] = res_stale
    all_d["flashvla_wiener_tgcmr_glide"] = res_glide
    out_p.write_text(json.dumps(all_d, indent=2), encoding="utf-8")
    print(f"Saved both Stale-Voxel and Action-Chunk Glide TG-CMR into {out_p}", flush=True)


if __name__ == "__main__":
    main()
