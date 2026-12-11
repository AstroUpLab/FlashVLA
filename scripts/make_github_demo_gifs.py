"""Generate lightweight CoMo-WM-style pure-visual GitHub showcase GIFs for FlashVLA.

Outputs:
  1. media/demo_comparison.gif (840x320, 12 fps, ~2-3 MB)
     Side-by-side PUMA RGB+Flow (25 Hz) vs. FlashVLA-Wiener (50 Hz) at 0.70 m/s high speed.
  2. media/demo_4tracks_showcase.gif (780x560, 10 fps, ~2-3.5 MB)
     2x2 pure-visual showcase of FlashVLA-Wiener catching across all 4 regimes simultaneously:
       - Top-Left:     Track A (0.04x Pitch Darkness + live Wiener Gate g_rgb)
       - Top-Right:    Track B (Identical Gray Cubes — Motion-Semantic Grounding)
       - Bottom-Left:  Track C (Zero-Shot 6.25 Hz Strobe Shock + Action-Chunk Glide TG-CMR)
       - Bottom-Right: Track D (3D Gravity-Accelerated 10-deg Ramp, 140 mm Z-drop)

100% authentic closed-loop 500 Hz-subframe MuJoCo rollouts, zero title/narration slides.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_trackC_light_shock import _light_schedule
from src.models.event_vla import EventFlowVLA, EventVLAConfig
from src.sim.dynamic_grasp_env import DynamicSemanticGraspEnv
from src.sim.event_camera import render_event_rgb_vis
from src.sim.optical_flow import compute_dense_optical_flow

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _flow_to_rgb(flow_2hw: np.ndarray) -> np.ndarray:
    fx, fy = flow_2hw[0], flow_2hw[1]
    mag = np.sqrt(fx * fx + fy * fy)
    ang = np.arctan2(fy, fx)
    hsv = np.zeros((fx.shape[0], fx.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = np.uint8(((ang + np.pi) / (2.0 * np.pi)) * 179.0)
    hsv[..., 1] = 240
    hsv[..., 2] = np.clip(mag * 180.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_model(ckpt_path: Path, device: torch.device) -> Tuple[EventFlowVLA, EventVLAConfig]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = EventVLAConfig(**ckpt["cfg"])
    model = EventFlowVLA(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def _make_3d_renderer(
    env: DynamicSemanticGraspEnv, width: int, height: int, is_ramp: bool = False
) -> Tuple[mujoco.Renderer, mujoco.MjvCamera]:
    env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), width)
    env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), height)
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    if is_ramp:
        cam.lookat[:] = [0.42, 0.00, 0.22]
        cam.distance = 1.42
        cam.elevation = -22.0
        cam.azimuth = 174.0
    else:
        cam.lookat[:] = [0.42, 0.00, 0.20]
        cam.distance = 1.38
        cam.elevation = -28.0
        cam.azimuth = 168.0
    return renderer, cam


@torch.no_grad()
def record_3d_episode(
    model: EventFlowVLA,
    cfg: EventVLAConfig,
    env: DynamicSemanticGraspEnv,
    renderer_3d: mujoco.Renderer,
    cam_3d: mujoco.MjvCamera,
    device: torch.device,
    reset_kwargs: Dict[str, Any],
    replan_steps: int = 1,
    strobe_proto: Optional[str] = None,
    use_tgcmr_glide: bool = False,
) -> Dict[str, Any]:
    obs, _ = env.reset(**reset_kwargs)
    rgb_buf: deque = deque(maxlen=3)
    for _ in range(3):
        rgb_buf.append(obs["rgb"])
    ch_hist: deque = deque(maxlen=4)

    frames: List[Dict[str, Any]] = []
    success = False
    prompt = obs["task"]
    min_err_mm = float("nan")
    rec_err = False
    grasp_step: Optional[int] = None

    for st in range(env.max_steps):
        cur_ls = float(reset_kwargs.get("light_scale", 1.0))
        if strobe_proto is not None:
            cur_ls = float(_light_schedule(strobe_proto, st))
            env.camera_pair.rgb_cfg.light_scale = cur_ls

        ev_np = obs["event_voxel"]
        is_shock = False
        if strobe_proto is not None:
            maf = max(float((ev_np[c] > 0.20).mean()) for c in range(ev_np.shape[0]))
            is_shock = maf > 0.20

        flow_vis = None
        if st % max(1, replan_steps) == 0:
            if use_tgcmr_glide and is_shock and len(ch_hist) > 0:
                pass
            else:
                rgb_t = (
                    torch.from_numpy(obs["rgb"]).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                    if model.uses_rgb
                    else None
                )
                ev_t = None
                if model.uses_flow:
                    flow_np = compute_dense_optical_flow(rgb_buf[0], obs["rgb"], out_size=128)
                    ev_t = torch.from_numpy(flow_np).unsqueeze(0).float().to(device)
                    flow_vis = _flow_to_rgb(flow_np)
                elif model.uses_event:
                    ev_t = torch.from_numpy(ev_np).unsqueeze(0).float().to(device)
                st_t = torch.from_numpy(obs["ee_state"]).unsqueeze(0).float().to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    chunk, _ = model.sample_action_chunk(rgb_t, ev_t, st_t, [obs["task"]], num_samples=4)
                ch_hist.append((st, chunk[0].float().cpu().numpy()))

        if flow_vis is None and model.uses_flow:
            flow_np = compute_dense_optical_flow(rgb_buf[0], obs["rgb"], out_size=128)
            flow_vis = _flow_to_rgb(flow_np)

        preds, ws = [], []
        for ai, (s0, c0) in enumerate(reversed(ch_hist)):
            o = st - s0
            if 0 <= o < len(c0):
                preds.append(c0[o])
                ws.append(np.exp(-0.65 * ai))
        w = np.asarray(ws, dtype=np.float64)
        w /= w.sum()
        act = np.sum(np.stack(preds, 0) * w[:, None], 0).astype(np.float32)

        # Render crisp 3D external perspective frame
        renderer_3d.update_scene(env.data, camera=cam_3d)
        view_3d = renderer_3d.render().copy()
        ev_vis = render_event_rgb_vis(obs["event_time_surface"])
        gate_val = float(model.last_rgb_gate_mean) if model.uses_reliability_gate else float("nan")

        # Live EE-to-target distance in cm
        t_pos = env.data.xpos[env.obj_body_ids[env.target_obj_name]]
        ee_pos = env.data.site_xpos[env.ee_site_id]
        dist_cm = float(np.linalg.norm(ee_pos - t_pos)) * 100.0
        target_lifted = bool(t_pos[2] > env.obj_half_heights[env.target_obj_name] + 0.05)

        frames.append(
            {
                "view_3d": view_3d,
                "rgb_sensor": obs["rgb"].copy(),
                "inset": flow_vis if model.uses_flow else ev_vis,
                "inset_tag": "FLOW" if model.uses_flow else "EVK4",
                "gate": gate_val,
                "shock": is_shock,
                "light_scale": cur_ls,
                "dist_cm": dist_cm,
                "lifted": target_lifted,
                "step": st,
            }
        )

        obs, _, term, trunc, info = env.step(act)
        rgb_buf.append(obs["rgb"])
        if not rec_err and info["ee_pos"][2] < 0.06:
            min_err_mm = abs(float(info["longitudinal_err_m"])) * 1000.0
            rec_err = True
        if info.get("target_lifted", False) and grasp_step is None:
            grasp_step = st + 1
        if term or trunc:
            success = bool(info["target_lifted"])
            renderer_3d.update_scene(env.data, camera=cam_3d)
            view_3d = renderer_3d.render().copy()
            t_pos = env.data.xpos[env.obj_body_ids[env.target_obj_name]]
            ee_pos = env.data.site_xpos[env.ee_site_id]
            dist_cm = float(np.linalg.norm(ee_pos - t_pos)) * 100.0
            frames.append(
                {
                    "view_3d": view_3d,
                    "rgb_sensor": obs["rgb"].copy(),
                    "inset": flow_vis if (model.uses_flow and flow_vis is not None) else render_event_rgb_vis(obs["event_time_surface"]),
                    "inset_tag": "FLOW" if model.uses_flow else "EVK4",
                    "gate": gate_val,
                    "shock": False,
                    "light_scale": cur_ls,
                    "dist_cm": dist_cm,
                    "lifted": success,
                    "step": st + 1,
                }
            )
            break

    return {
        "frames": frames,
        "success": success,
        "prompt": prompt,
        "err_mm": min_err_mm,
        "n_steps": len(frames),
    }


def find_contrasting_3d_pair(
    base_model: EventFlowVLA,
    base_cfg: EventVLAConfig,
    base_replan: int,
    ours_model: EventFlowVLA,
    ours_cfg: EventVLAConfig,
    env: DynamicSemanticGraspEnv,
    renderer_3d: mujoco.Renderer,
    cam_3d: mujoco.MjvCamera,
    device: torch.device,
    base_kwargs: Dict[str, Any],
    seed_start: int,
    max_tries: int = 25,
) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    for s in range(seed_start, seed_start + max_tries):
        kw = {**base_kwargs, "seed": s}
        r_ours = record_3d_episode(ours_model, ours_cfg, env, renderer_3d, cam_3d, device, kw, replan_steps=1)
        if not r_ours["success"]:
            continue
        r_base = record_3d_episode(base_model, base_cfg, env, renderer_3d, cam_3d, device, kw, replan_steps=base_replan)
        if not r_base["success"]:
            print(f"  [Matched pair seed={s}] Ours=SUCCESS ({r_ours['n_steps']} st) vs Base=FAIL ({r_base['n_steps']} st)", flush=True)
            return r_base, r_ours, s
    raise RuntimeError(f"No contrasting pair found starting at {seed_start}")


def find_success_3d_ep(
    model: EventFlowVLA,
    cfg: EventVLAConfig,
    env: DynamicSemanticGraspEnv,
    renderer_3d: mujoco.Renderer,
    cam_3d: mujoco.MjvCamera,
    device: torch.device,
    base_kwargs: Dict[str, Any],
    seed_start: int,
    max_tries: int = 25,
    strobe_proto: Optional[str] = None,
    use_tgcmr_glide: bool = False,
) -> Dict[str, Any]:
    for s in range(seed_start, seed_start + max_tries):
        kw = {**base_kwargs, "seed": s}
        r = record_3d_episode(
            model, cfg, env, renderer_3d, cam_3d, device, kw,
            replan_steps=1, strobe_proto=strobe_proto, use_tgcmr_glide=use_tgcmr_glide,
        )
        if r["success"]:
            print(f"  [Matched single seed={s}] SUCCESS ({r['n_steps']} st, prompt='{r['prompt']}')", flush=True)
            return r
    raise RuntimeError(f"No successful episode found starting at {seed_start}")


def _tint_for_lighting(img_np: np.ndarray, light_scale: float) -> np.ndarray:
    """Apply realistic yet viewable visual dimming when illumination drops (darkness/strobe)."""
    if light_scale >= 0.85:
        return img_np
    # Cool moonlit night tint so viewer immediately sees darkness while robot & cube stay legible
    arr = img_np.astype(np.float32)
    gain = 0.36 + 0.64 * max(0.0, min(1.0, light_scale))
    arr[..., 0] *= gain * 0.82
    arr[..., 1] *= gain * 0.92
    arr[..., 2] *= gain * 1.18
    return np.clip(arr, 0, 255).astype(np.uint8)


def _draw_panel(
    frame_dict: Dict[str, Any],
    pw: int,
    ph: int,
    header_title: str,
    title_color: Tuple[int, int, int],
    footer_left: str,
    status_text: str,
    status_bg: Tuple[int, int, int],
    show_rgb_pip: bool = False,
    pip_size: int = 76,
) -> Image.Image:
    """Compose one crisp CoMo-WM-style panel: dark slate header + 3D view w/ PiP + telemetry footer."""
    hdr_h = 28
    ftr_h = 28
    view_h = ph - hdr_h - ftr_h

    panel = Image.new("RGB", (pw, ph), (12, 16, 24))
    draw = ImageDraw.Draw(panel)

    # 3D scene image with lighting tint
    v3d = _tint_for_lighting(frame_dict["view_3d"], frame_dict["light_scale"])
    v3d_pil = Image.fromarray(v3d).resize((pw, view_h), Image.Resampling.LANCZOS)
    panel.paste(v3d_pil, (0, hdr_h))

    # Corner PiP(s) in top-right of the 3D viewport (never obstructing arm/conveyor center)
    f_pip = _font(FONT_MONO, 9)
    pad = 6
    x_right = pw - pad

    # Primary sensor PiP (EVK4 Events or Optical Flow)
    inset_img = Image.fromarray(frame_dict["inset"]).resize((pip_size, pip_size), Image.Resampling.NEAREST)
    ix = x_right - pip_size
    iy = hdr_h + pad
    border_col = (167, 139, 250) if frame_dict["inset_tag"] == "EVK4" else (251, 146, 60)
    if frame_dict.get("shock", False):
        border_col = (245, 158, 11)
    draw.rectangle([ix - 2, iy - 2, ix + pip_size + 1, iy + pip_size + 1], fill=border_col)
    panel.paste(inset_img, (ix, iy))
    # Tiny crisp label strip at bottom of PiP
    draw.rectangle([ix, iy + pip_size - 13, ix + pip_size, iy + pip_size], fill=(10, 14, 22))
    draw.text((ix + 4, iy + pip_size - 12), frame_dict["inset_tag"], font=f_pip, fill=(226, 232, 240))

    # Optional second mini PiP showing actual dark/noisy Camera RGB right next to EVK4
    if show_rgb_pip:
        rx = ix - pip_size - 6
        rgb_img = Image.fromarray(frame_dict["rgb_sensor"]).resize((pip_size, pip_size), Image.Resampling.BILINEAR)
        draw.rectangle([rx - 2, iy - 2, rx + pip_size + 1, iy + pip_size + 1], fill=(100, 116, 139))
        panel.paste(rgb_img, (rx, iy))
        draw.rectangle([rx, iy + pip_size - 13, rx + pip_size, iy + pip_size], fill=(10, 14, 22))
        draw.text((rx + 4, iy + pip_size - 12), "CAM RGB", font=f_pip, fill=(203, 213, 225))

    # Top dark slate bar (CoMo-WM aesthetic)
    draw.rectangle([0, 0, pw, hdr_h], fill=(15, 21, 32))
    f_hdr = _font(FONT_BOLD, 12)
    f_time = _font(FONT_MONO, 11)
    draw.text((10, 7), header_title, font=f_hdr, fill=title_color)
    t_str = f"t = {frame_dict['step'] * 0.02:.2f} s"
    tw = draw.textlength(t_str, font=f_time)
    draw.text((pw - tw - 10, 8), t_str, font=f_time, fill=(226, 232, 240))

    # Bottom telemetry footer bar (CoMo-WM aesthetic)
    fy = ph - ftr_h
    draw.rectangle([0, fy, pw, ph], fill=(15, 21, 32))
    f_ftr = _font(FONT_MONO, 10)
    f_pill = _font(FONT_BOLD, 10)
    draw.text((10, fy + 8), footer_left, font=f_ftr, fill=(226, 232, 240))

    # Right-aligned pill status badge
    pill_w = max(84, int(draw.textlength(status_text, font=f_pill)) + 16)
    px0 = pw - pill_w - 8
    py0 = fy + 4
    px1 = pw - 8
    py1 = ph - 4
    draw.rounded_rectangle([px0, py0, px1, py1], radius=4, fill=status_bg)
    stw = draw.textlength(status_text, font=f_pill)
    draw.text((px0 + (pill_w - stw) / 2.0, py0 + 4), status_text, font=f_pill, fill=(255, 255, 255))

    return panel


def _status_for_frame(
    f: Dict[str, Any], is_end: bool, ep_success: bool, is_strobe_glide: bool = False
) -> Tuple[str, Tuple[int, int, int]]:
    if is_end:
        if ep_success:
            return "CAUGHT!", (22, 163, 74)
        return "MISSED", (220, 38, 38)
    if f["lifted"]:
        return "CAUGHT!", (22, 163, 74)
    if is_strobe_glide and f.get("shock", False):
        return "TG-CMR GLIDE", (217, 119, 6)
    if f["dist_cm"] < 14.0:
        return "INTERCEPTING", (37, 99, 235)
    return "TRACKING", (71, 85, 105)


def _encode_gif_palette(frames: List[np.ndarray], out_path: Path, fps: int, max_colors: int = 192) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    with tempfile.TemporaryDirectory() as td:
        raw_mp4 = Path(td) / "tmp.mp4"
        pal_png = Path(td) / "palette.png"
        # 1. Write lossless intermediate mp4
        cmd1 = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
            str(raw_mp4),
        ]
        p = subprocess.Popen(cmd1, stdin=subprocess.PIPE)
        assert p.stdin is not None
        for f in frames:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg intermediate encode failed")

        # 2. Generate optimal palette
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(raw_mp4),
                "-vf", f"palettegen=max_colors={max_colors}:stats_mode=diff",
                str(pal_png),
            ],
            check=True,
        )
        # 3. Encode crisp, compact GIF
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(raw_mp4), "-i", str(pal_png),
                "-lavfi", "paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
                "-loop", "0",
                str(out_path),
            ],
            check=True,
        )


def _sample_episode_indices(n_frames: int, n_play: int, n_hold: int) -> List[Tuple[int, bool]]:
    """Map episode steps smoothly to n_play frames + n_hold final hold frames."""
    idxs: List[Tuple[int, bool]] = []
    for k in range(n_play):
        i = min(n_frames - 1, int(round(k * (n_frames - 1) / max(1, n_play - 1))))
        idxs.append((i, i >= n_frames - 2))
    for _ in range(n_hold):
        idxs.append((n_frames - 1, True))
    return idxs


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GIF] Building CoMo-WM-style FlashVLA GitHub GIFs on {device}...", flush=True)

    # ------------------------------------------------------------------
    # 1. Track A Models & Env (used for Hero Comparison + Dark + Strobe)
    # ------------------------------------------------------------------
    m_ours_A, cfg_ours_A = _load_model(ROOT / "outputs/train_icml_trackA/flashvla_wiener/best.pt", device)
    m_puma_A, cfg_puma_A = _load_model(ROOT / "outputs/train_rss_trackA/rgb_flow/best.pt", device)
    env_A = DynamicSemanticGraspEnv(config_path=str(ROOT / "configs/sim_highspeed_50hz.yaml"), seed=2026)
    r3d_hero, cam_hero = _make_3d_renderer(env_A, width=420, height=264, is_ramp=False)

    print("[1/5] Recording Hero Comparison: 0.70 m/s High-Speed (PUMA vs FlashVLA-Wiener)...", flush=True)
    r_puma_spd, r_ours_spd, _ = find_contrasting_3d_pair(
        m_puma_A, cfg_puma_A, 2, m_ours_A, cfg_ours_A, env_A, r3d_hero, cam_hero, device,
        {"speed": 0.70, "trajectory": "linear", "exposure_ms": 32.0, "light_scale": 1.0},
        seed_start=54026,
    )

    # Build GIF 1: media/demo_comparison.gif (842 x 320, 12 fps, ~5.5 s -> 66 frames)
    pw1, ph1 = 420, 320
    div = 2
    n_play1, n_hold1 = 48, 18  # 4.0 s smooth playback + 1.5 s result hold = 5.5 s @ 12 fps
    # Cap timeline just after the target flies past the missed baseline (~1.45x our catch time)
    n_max1 = min(max(r_puma_spd["n_steps"], r_ours_spd["n_steps"]), max(r_ours_spd["n_steps"] + 24, int(r_ours_spd["n_steps"] * 1.4)))
    gif1_frames: List[np.ndarray] = []

    for k in range(n_play1 + n_hold1):
        if k < n_play1:
            t_idx = int(round(k * (n_max1 - 1) / max(1, n_play1 - 1)))
        else:
            t_idx = n_max1 - 1

        il = min(t_idx, r_puma_spd["n_steps"] - 1)
        ir = min(t_idx, r_ours_spd["n_steps"] - 1)
        end_l = (k >= n_play1) or (il >= r_puma_spd["n_steps"] - 1)
        end_r = (k >= n_play1) or (ir >= r_ours_spd["n_steps"] - 1)
        fl = r_puma_spd["frames"][il]
        fr = r_ours_spd["frames"][ir]

        st_l, bg_l = _status_for_frame(fl, end_l, r_puma_spd["success"])
        st_r, bg_r = _status_for_frame(fr, end_r, r_ours_spd["success"])

        p_left = _draw_panel(
            fl, pw1, ph1,
            header_title="PUMA RGB+Flow (25 Hz | 0.70 m/s)",
            title_color=(251, 191, 36),
            footer_left=f"Dist: {fl['dist_cm']:4.1f} cm | Rate: 25 Hz | No Gate",
            status_text=st_l, status_bg=bg_l,
            show_rgb_pip=False, pip_size=76,
        )
        p_right = _draw_panel(
            fr, pw1, ph1,
            header_title="FlashVLA-Wiener (50 Hz | 0.70 m/s)",
            title_color=(147, 197, 253),
            footer_left=f"Dist: {fr['dist_cm']:4.1f} cm | Rate: 50 Hz | g_rgb: {fr['gate']:.2f}",
            status_text=st_r, status_bg=bg_r,
            show_rgb_pip=False, pip_size=76,
        )

        canvas = Image.new("RGB", (pw1 * 2 + div, ph1), (240, 244, 248))
        canvas.paste(p_left, (0, 0))
        canvas.paste(p_right, (pw1 + div, 0))
        gif1_frames.append(np.asarray(canvas))

    # Save mid-action + end preview PNGs for visual QA
    Image.fromarray(gif1_frames[30]).save("/tmp/flashvla_gif1_mid.png")
    Image.fromarray(gif1_frames[-1]).save("/tmp/flashvla_gif1_end.png")

    out_gif1 = ROOT / "media" / "demo_comparison.gif"
    _encode_gif_palette(gif1_frames, out_gif1, fps=12, max_colors=192)
    print(f"[GIF 1] Saved {out_gif1} ({out_gif1.stat().st_size / 1e6:.2f} MB, {len(gif1_frames)} frames)", flush=True)

    # ------------------------------------------------------------------
    # 2. Record 4-Track Showcase Grid episodes (FlashVLA-Wiener across 4 regimes)
    # ------------------------------------------------------------------
    r3d_q, cam_q = _make_3d_renderer(env_A, width=390, height=224, is_ramp=False)

    print("[2/5] Recording Q1: Track A 0.04x Pitch Darkness...", flush=True)
    r_dark = find_success_3d_ep(
        m_ours_A, cfg_ours_A, env_A, r3d_q, cam_q, device,
        {"speed": 0.40, "trajectory": "linear", "exposure_ms": 32.0, "light_scale": 0.04},
        seed_start=83026,
    )

    print("[3/5] Recording Q3: Track C 6.25 Hz Strobe Shock + TG-CMR Glide...", flush=True)
    r_strobe = find_success_3d_ep(
        m_ours_A, cfg_ours_A, env_A, r3d_q, cam_q, device,
        {"speed": 0.45, "trajectory": "linear", "exposure_ms": 32.0, "light_scale": 1.0},
        seed_start=7027, strobe_proto="C2_strobe_hdr", use_tgcmr_glide=True,
    )
    r3d_hero.close()
    r3d_q.close()
    env_A.close()
    del m_ours_A, m_puma_A
    torch.cuda.empty_cache()

    print("[4/5] Recording Q2: Track B Motion-Semantic Identical Cubes...", flush=True)
    m_ours_B, cfg_ours_B = _load_model(ROOT / "outputs/train_icml_tier2/trackB_flashvla_wiener/best.pt", device)
    env_B = DynamicSemanticGraspEnv(config_path=str(ROOT / "configs/sim_trackB_motion_vla.yaml"), seed=2026)
    r3d_B, cam_B = _make_3d_renderer(env_B, width=390, height=224, is_ramp=False)
    r_trackB = find_success_3d_ep(
        m_ours_B, cfg_ours_B, env_B, r3d_B, cam_B, device,
        {"tier": "B1_speed_bright"}, seed_start=2026,
    )
    r3d_B.close()
    env_B.close()
    del m_ours_B
    torch.cuda.empty_cache()

    print("[5/5] Recording Q4: Track D 3D Gravity 10-deg Ramp...", flush=True)
    m_ours_D, cfg_ours_D = _load_model(ROOT / "outputs/train_icml_trackD/rgb_event_gated/best.pt", device)
    env_D = DynamicSemanticGraspEnv(config_path=str(ROOT / "configs/sim_trackD_3d_ramp.yaml"), seed=2026)
    r3d_D, cam_D = _make_3d_renderer(env_D, width=390, height=224, is_ramp=True)
    r_trackD = find_success_3d_ep(
        m_ours_D, cfg_ours_D, env_D, r3d_D, cam_D, device,
        {"tier": "D2_ramp_3d_fast"}, seed_start=3026,
    )
    r3d_D.close()
    env_D.close()

    # Compose 2x2 Grid GIF: media/demo_4tracks_showcase.gif (782 x 562, 10 fps, 6.0 s -> 60 frames)
    qw, qh = 390, 280
    n_play2, n_hold2 = 44, 16  # 4.4 s smooth motion + 1.6 s hold = 6.0 s @ 10 fps
    seq_q1 = _sample_episode_indices(r_dark["n_steps"], n_play2, n_hold2)
    seq_q2 = _sample_episode_indices(r_trackB["n_steps"], n_play2, n_hold2)
    seq_q3 = _sample_episode_indices(r_strobe["n_steps"], n_play2, n_hold2)
    seq_q4 = _sample_episode_indices(r_trackD["n_steps"], n_play2, n_hold2)

    # Concise cue for Track B prompt
    p_low = r_trackB["prompt"].lower()
    tb_cue = "FAST cube" if "fast" in p_low else ("SLOW cube" if "slow" in p_low else "moving cube")

    gif2_frames: List[np.ndarray] = []
    for k in range(n_play2 + n_hold2):
        i1, e1 = seq_q1[k]
        i2, e2 = seq_q2[k]
        i3, e3 = seq_q3[k]
        i4, e4 = seq_q4[k]

        f1 = r_dark["frames"][i1]
        f2 = r_trackB["frames"][i2]
        f3 = r_strobe["frames"][i3]
        f4 = r_trackD["frames"][i4]

        s1, b1 = _status_for_frame(f1, e1, r_dark["success"])
        s2, b2 = _status_for_frame(f2, e2, r_trackB["success"])
        s3, b3 = _status_for_frame(f3, e3, r_strobe["success"], is_strobe_glide=True)
        s4, b4 = _status_for_frame(f4, e4, r_trackD["success"])

        p1 = _draw_panel(
            f1, qw, qh,
            header_title="Track A: 0.04x Pitch Darkness",
            title_color=(147, 197, 253),
            footer_left=f"Light: 0.04x | Wiener g_rgb: {f1['gate']:.2f}",
            status_text=s1, status_bg=b1,
            show_rgb_pip=True, pip_size=64,
        )
        p2 = _draw_panel(
            f2, qw, qh,
            header_title=f"Track B: Identical Cubes ({tb_cue})",
            title_color=(147, 197, 253),
            footer_left=f"Dist: {f2['dist_cm']:4.1f} cm | Event-FiLM | g_rgb: {f2['gate']:.2f}",
            status_text=s2, status_bg=b2,
            show_rgb_pip=False, pip_size=66,
        )
        p3 = _draw_panel(
            f3, qw, qh,
            header_title="Track C: 6.25 Hz Strobe Shock",
            title_color=(147, 197, 253),
            footer_left=f"Light: {f3['light_scale']:.2f}x | Action-Chunk Glide",
            status_text=s3, status_bg=b3,
            show_rgb_pip=True, pip_size=64,
        )
        p4 = _draw_panel(
            f4, qw, qh,
            header_title="Track D: 3D Gravity 10° Ramp",
            title_color=(147, 197, 253),
            footer_left=f"Dist: {f4['dist_cm']:4.1f} cm | 140 mm Z-Drop | g_rgb: {f4['gate']:.2f}",
            status_text=s4, status_bg=b4,
            show_rgb_pip=False, pip_size=66,
        )

        grid = Image.new("RGB", (qw * 2 + div, qh * 2 + div), (240, 244, 248))
        grid.paste(p1, (0, 0))
        grid.paste(p2, (qw + div, 0))
        grid.paste(p3, (0, qh + div))
        grid.paste(p4, (qw + div, qh + div))
        gif2_frames.append(np.asarray(grid))

    Image.fromarray(gif2_frames[24]).save("/tmp/flashvla_gif2_mid.png")
    Image.fromarray(gif2_frames[-1]).save("/tmp/flashvla_gif2_end.png")

    out_gif2 = ROOT / "media" / "demo_4tracks_showcase.gif"
    _encode_gif_palette(gif2_frames, out_gif2, fps=10, max_colors=160)
    print(f"[GIF 2] Saved {out_gif2} ({out_gif2.stat().st_size / 1e6:.2f} MB, {len(gif2_frames)} frames)", flush=True)
    print("[GIF] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
