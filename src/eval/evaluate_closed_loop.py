"""Closed-loop MuJoCo evaluation for EventFlowVLA policies.

Measures:
- Grasp Success Rate (%) across L1/L2/L3 tiers AND explicit speed sweeps (0.1 -> 0.5 m/s)
- Semantic Grounding Accuracy (% of episodes approaching the language-specified object)
- Longitudinal Interception Lag Error (mm) when gripper first descends near grasp height
- Policy inference latency (ms) and optional Asynchronous VLM Caching speedups
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.event_vla import EventFlowVLA, EventVLAConfig
from src.sim.dynamic_grasp_env import DynamicSemanticGraspEnv
from src.sim.event_camera import render_event_rgb_vis
from src.sim.optical_flow import compute_dense_optical_flow


def compute_tabletop_homography(env: DynamicSemanticGraspEnv, plane_z: float = 0.025) -> np.ndarray:
    """Compute 3x3 2D tabletop homography H mapping event_cam pixels -> rgb_cam pixels at z=plane_z."""
    import mujoco

    mujoco.mj_forward(env.model, env.data)
    H_img, W_img = env.img_h, env.img_w

    def _project(cam_id: int, pts_world: np.ndarray) -> np.ndarray:
        cam_pos = env.data.cam_xpos[cam_id]
        cam_rot = env.data.cam_xmat[cam_id].reshape(3, 3)
        fovy = float(env.model.cam_fovy[cam_id])
        f = (H_img / 2.0) / np.tan(np.deg2rad(fovy) / 2.0)
        uvs = []
        for pw in pts_world:
            pc = cam_rot.T @ (pw - cam_pos)
            d = -pc[2]
            u = (W_img / 2.0) + f * (pc[0] / d)
            v = (H_img / 2.0) - f * (pc[1] / d)
            uvs.append([u, v])
        return np.asarray(uvs, dtype=np.float32)

    pts_world = np.array(
        [
            [0.35, -0.30, plane_z],
            [0.65, -0.30, plane_z],
            [0.65, 0.30, plane_z],
            [0.35, 0.30, plane_z],
        ],
        dtype=np.float64,
    )
    pts_ev = _project(env.event_cam_id, pts_world)
    pts_rgb = _project(env.rgb_cam_id, pts_world)
    return cv2.getPerspectiveTransform(pts_ev, pts_rgb)


def evaluate_policy(
    ckpt_path: Path,
    tiers: Optional[List[str]] = None,
    config_path: Optional[str] = None,
    episodes_per_tier: int = 20,
    replan_steps: int = 1,
    temporal_ensemble: bool = True,
    ensemble_decay: float = 0.65,
    flow_samples: int = 4,
    flow_steps: Optional[int] = None,
    vlm_cache_interval: int = 1,
    speed_sweep: Optional[List[float]] = None,
    episodes_per_speed: int = 12,
    light_sweep: Optional[List[float]] = None,
    episodes_per_light: int = 12,
    rectify_event_homography: bool = False,
    homography_plane_z: float = 0.025,
    save_video_dir: Optional[Path] = None,
    run_tag: Optional[str] = None,
    seed: int = 2026,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = EventVLAConfig(**ckpt["cfg"])

    model = EventFlowVLA(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    env = DynamicSemanticGraspEnv(config_path=config_path, seed=seed)
    event_H: Optional[np.ndarray] = None
    if rectify_event_homography and env.separate_event_cam:
        event_H = compute_tabletop_homography(env, plane_z=homography_plane_z)
    warp_latencies_ms: List[float] = []
    if not tiers:
        tiers = list(env.cfg["task"]["tiers"].keys())
    results: Dict[str, Any] = {
        "mode": cfg.mode,
        "ckpt": str(ckpt_path),
        "vlm_cache_interval": vlm_cache_interval,
        "temporal_ensemble": temporal_ensemble,
        "rectify_event_homography": bool(event_H is not None),
        "tiers": {},
        "speed_sweep": {},
        "light_sweep": {},
    }

    def _run_condition(
        label: str,
        num_eps: int,
        reset_kwargs_fn,
        record_first_ep_video: Optional[Path] = None,
    ) -> Dict[str, float]:
        successes = 0
        wrong_objs = 0
        semantic_hits = 0
        longitudinal_errs_mm: List[float] = []
        infer_latencies_ms: List[float] = []
        rgb_gates: List[float] = []
        video_frames: List[np.ndarray] = []

        for ep in range(num_eps):
            obs, _info = env.reset(**reset_kwargs_fn(ep))
            hist_stride = max(1, int(getattr(cfg, "rgb_history_stride", 1)))
            buf_len = max((cfg.rgb_history_len - 1) * hist_stride + 1, 3)
            rgb_buf: deque = deque(maxlen=buf_len)
            for _ in range(buf_len):
                rgb_buf.append(obs["rgb"])

            action_queue: deque = deque()
            # Temporal ensembling buffer: list of (start_step, chunk_np)
            chunk_history: deque = deque(maxlen=4)
            cached_vlm: Optional[Any] = None
            replan_count = 0
            recorded_grasp_err = False
            min_ee_z = 1e9
            best_semantic_aligned = False
            ep_lifted_target = False
            ep_lifted_wrong = False

            for step_t in range(env.max_steps):
                need_replan = temporal_ensemble or (len(action_queue) == 0)
                if need_replan and (not temporal_ensemble or step_t % max(1, replan_steps) == 0):
                    rgb_t: Optional[torch.Tensor] = None
                    ev_t: Optional[torch.Tensor] = None

                    if model.uses_rgb:
                        if cfg.mode == "rgb_history":
                            buf_list = list(rgb_buf)
                            n_buf = len(buf_list)
                            h_idxs = [
                                max(0, n_buf - 1 - hist_stride * (cfg.rgb_history_len - 1 - k))
                                for k in range(cfg.rgb_history_len)
                            ]
                            arr = np.stack([buf_list[i] for i in h_idxs], axis=0)
                            rgb_t = (
                                torch.from_numpy(arr)
                                .permute(0, 3, 1, 2)
                                .unsqueeze(0)
                                .float()
                                .to(device)
                                / 255.0
                            )
                        else:
                            rgb_t = (
                                torch.from_numpy(obs["rgb"])
                                .permute(2, 0, 1)
                                .unsqueeze(0)
                                .float()
                                .to(device)
                                / 255.0
                            )

                    if model.uses_flow:
                        # True 25 Hz inter-frame dense optical flow (2 steps ago -> current at 50 Hz)
                        prev_rgb = rgb_buf[-3]
                        flow_np = compute_dense_optical_flow(prev_rgb, obs["rgb"], out_size=128)
                        ev_t = torch.from_numpy(flow_np).unsqueeze(0).float().to(device)
                    elif model.uses_event:
                        ev_np = obs["event_voxel"]
                        if event_H is not None:
                            t_w0 = time.perf_counter()
                            # Warp (C, H, W) -> (H, W, C) -> cv2.warpPerspective -> (C, H, W)
                            ev_hwc = np.transpose(ev_np, (1, 2, 0))
                            ev_warp = cv2.warpPerspective(
                                ev_hwc,
                                event_H,
                                (ev_np.shape[2], ev_np.shape[1]),
                                flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=0,
                            )
                            ev_np = np.transpose(ev_warp, (2, 0, 1)).astype(np.float32)
                            warp_latencies_ms.append((time.perf_counter() - t_w0) * 1000.0)
                        ev_t = torch.from_numpy(ev_np).unsqueeze(0).float().to(device)

                    state_t = torch.from_numpy(obs["ee_state"]).unsqueeze(0).float().to(device)
                    use_cache = (
                        cfg.mode in ("rgb_event_expert", "rgb_event_gated")
                        and vlm_cache_interval > 1
                        and cached_vlm is not None
                        and (replan_count % vlm_cache_interval != 0)
                    )

                    t_inf0 = time.perf_counter()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        chunk, vlm_tok = model.sample_action_chunk(
                            rgb=rgb_t,
                            event_voxel=ev_t,
                            state=state_t,
                            tasks=[obs["task"]],
                            cached_vlm_tokens=cached_vlm if use_cache else None,
                            flow_steps=flow_steps,
                            num_samples=flow_samples,
                        )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    infer_latencies_ms.append((time.perf_counter() - t_inf0) * 1000.0)
                    if model.uses_reliability_gate:
                        rgb_gates.append(model.last_rgb_gate_mean)

                    if not use_cache:
                        cached_vlm = vlm_tok
                    replan_count += 1

                    chunk_np = chunk[0].float().cpu().numpy()
                    if temporal_ensemble:
                        chunk_history.append((step_t, chunk_np))
                    else:
                        for k in range(min(replan_steps, len(chunk_np))):
                            action_queue.append(chunk_np[k])

                if temporal_ensemble:
                    preds = []
                    weights = []
                    for age_idx, (st_t, ch_np) in enumerate(reversed(chunk_history)):
                        offset = step_t - st_t
                        if 0 <= offset < len(ch_np):
                            preds.append(ch_np[offset])
                            weights.append(np.exp(-ensemble_decay * age_idx))
                    w_arr = np.asarray(weights, dtype=np.float64)
                    w_arr /= np.sum(w_arr)
                    action = np.sum(np.stack(preds, axis=0) * w_arr[:, None], axis=0).astype(np.float32)
                else:
                    action = action_queue.popleft()

                obs, _reward, terminated, truncated, step_info = env.step(action)
                rgb_buf.append(obs["rgb"])

                if record_first_ep_video is not None and ep == 0:
                    ev_vis = render_event_rgb_vis(obs["event_time_surface"])
                    video_frames.append(np.concatenate([obs["rgb"], ev_vis], axis=1))

                # Track which object the gripper actually commits to at its lowest grasp descent height
                cur_ee_z = float(step_info["ee_pos"][2])
                if cur_ee_z < min_ee_z:
                    min_ee_z = cur_ee_z
                    best_semantic_aligned = bool(step_info["semantic_aligned"])

                if not recorded_grasp_err and cur_ee_z < 0.06:
                    longitudinal_errs_mm.append(step_info["longitudinal_err_m"] * 1000.0)
                    recorded_grasp_err = True

                if terminated or truncated:
                    if step_info["target_lifted"]:
                        successes += 1
                        ep_lifted_target = True
                    if step_info["wrong_object_lifted"]:
                        wrong_objs += 1
                        ep_lifted_wrong = True
                    break

            if ep_lifted_target:
                semantic_hits += 1
            elif not ep_lifted_wrong and best_semantic_aligned:
                semantic_hits += 1

        if record_first_ep_video is not None and video_frames:
            record_first_ep_video.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(record_first_ep_video, video_frames, fps=env.control_hz)

        cond_res = {
            "success_rate": successes / num_eps,
            "wrong_object_rate": wrong_objs / num_eps,
            "semantic_accuracy": semantic_hits / num_eps,
            "mean_longitudinal_err_mm": float(np.mean(longitudinal_errs_mm))
            if longitudinal_errs_mm
            else float("nan"),
            "abs_longitudinal_err_mm": float(np.mean(np.abs(longitudinal_errs_mm)))
            if longitudinal_errs_mm
            else float("nan"),
            "mean_infer_ms": float(np.mean(infer_latencies_ms)) if infer_latencies_ms else 0.0,
            "mean_rgb_gate": float(np.mean(rgb_gates)) if rgb_gates else float("nan"),
        }
        gate_str = f" | Gate={cond_res['mean_rgb_gate']:.2f}" if rgb_gates else ""
        print(
            f"[{cfg.mode:16s} | {label:17s}] SR={100*cond_res['success_rate']:5.1f}% | "
            f"SemAcc={100*cond_res['semantic_accuracy']:5.1f}% | Wrong={100*cond_res['wrong_object_rate']:4.1f}% | "
            f"LagErr={cond_res['mean_longitudinal_err_mm']:+6.1f}mm (|err|={cond_res['abs_longitudinal_err_mm']:5.1f}mm) | "
            f"Infer={cond_res['mean_infer_ms']:5.1f}ms{gate_str}"
        )
        return cond_res

    tag = run_tag or cfg.mode
    for t_idx, tier in enumerate(tiers):
        vid_out = (save_video_dir / f"policy_{tag}_{tier}.mp4") if save_video_dir is not None else None
        results["tiers"][tier] = _run_condition(
            label=tier,
            num_eps=episodes_per_tier,
            reset_kwargs_fn=lambda ep, _t=tier, _ti=t_idx: {"tier": _t, "seed": seed + _ti * 1000 + ep},
            record_first_ep_video=vid_out,
        )

    if speed_sweep:
        for s_idx, spd in enumerate(speed_sweep):
            key = f"{spd:.2f}"
            results["speed_sweep"][key] = _run_condition(
                label=f"v={spd:.2f}m/s",
                num_eps=episodes_per_speed,
                reset_kwargs_fn=lambda ep, _s=spd, _si=s_idx: {
                    "speed": _s,
                    "trajectory": "linear",
                    "exposure_ms": 32.0,
                    "light_scale": 1.0,
                    "seed": seed + 50000 + _si * 1000 + ep,
                },
            )

    if light_sweep:
        for l_idx, ls in enumerate(light_sweep):
            key = f"{ls:.2f}"
            results["light_sweep"][key] = _run_condition(
                label=f"light={ls:.2f}x",
                num_eps=episodes_per_light,
                reset_kwargs_fn=lambda ep, _l=ls, _li=l_idx: {
                    "speed": 0.40,
                    "trajectory": "linear",
                    "exposure_ms": 32.0,
                    "light_scale": _l,
                    "seed": seed + 80000 + _li * 1000 + ep,
                },
            )

    if warp_latencies_ms:
        results["mean_homography_warp_ms"] = float(np.mean(warp_latencies_ms))
        print(f"[Homography] Mean 10-ch warpPerspective latency: {results['mean_homography_warp_ms']:.3f} ms")
    env.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop evaluation of EventFlowVLA")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--tiers", nargs="*", default=None)
    parser.add_argument("--episodes-per-tier", type=int, default=20)
    parser.add_argument("--replan-steps", type=int, default=1)
    parser.add_argument("--no-temporal-ensemble", action="store_true")
    parser.add_argument("--flow-samples", type=int, default=4)
    parser.add_argument("--flow-steps", type=int, default=None)
    parser.add_argument("--vlm-cache-interval", type=int, default=1)
    parser.add_argument("--speed-sweep", type=float, nargs="*", default=[0.15, 0.30, 0.45, 0.60, 0.70])
    parser.add_argument("--episodes-per-speed", type=int, default=12)
    parser.add_argument("--light-sweep", type=float, nargs="*", default=[1.00, 0.20, 0.08, 0.04])
    parser.add_argument("--episodes-per-light", type=int, default=12)
    parser.add_argument("--save-video-dir", type=str, default=None)
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    res = evaluate_policy(
        ckpt_path=Path(args.ckpt),
        tiers=args.tiers,
        config_path=args.config,
        episodes_per_tier=args.episodes_per_tier,
        replan_steps=args.replan_steps,
        temporal_ensemble=not args.no_temporal_ensemble,
        flow_samples=args.flow_samples,
        flow_steps=args.flow_steps,
        vlm_cache_interval=args.vlm_cache_interval,
        speed_sweep=args.speed_sweep,
        episodes_per_speed=args.episodes_per_speed,
        light_sweep=args.light_sweep,
        episodes_per_light=args.episodes_per_light,
        save_video_dir=Path(args.save_video_dir) if args.save_video_dir else None,
        run_tag=args.run_tag,
        seed=args.seed,
    )
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
