"""Build the unified RSS 2027 FlashVLA Showcase Dashboard & Publication Figures.

Generates:
  - Track A (1,200 eps, 50 Hz): speed sweep, low-light HDR sweep, 3-tier bars, SNR gate curve
  - Track B (800 eps, Motion-Semantic Multi-Object VLA): 3-tier SR + SemAcc comparison chart
  - Sim-to-Real Mounting Ablation: EVK4 stereo baseline sensitivity chart (0 / 2.5 / 6.0 cm)
  - Live HTML showcase page at outputs/sim_verify/index.html
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "outputs" / "sim_verify"
TRACKA_TRAIN = ROOT / "outputs" / "train_rss_trackA"
TRACKA_EVAL = ROOT / "outputs" / "eval_rss_trackA"
TRACKB_TRAIN = ROOT / "outputs" / "train_rss_trackB"
TRACKB_EVAL = ROOT / "outputs" / "eval_rss_trackB"
TRACKB_VERIFY = ROOT / "outputs" / "trackB_verify"

DISPLAY_ORDER = [
    ("rgb_only", "B0: RGB-Only (25Hz)", "#94a3b8", "--"),
    ("rgb_flow", "C1: PUMA-style (25Hz RGB+Flow)", "#fb923c", ":"),
    ("evla_adapter", "C2: E-VLA-style (25Hz Adapter)", "#f472b6", "-."),
    ("event_only", "B2: Event-Only (50Hz EVK4)", "#ef4444", "-"),
    ("rgb_event_vlm", "Ours-Naive: RGB+Event (No Gate)", "#38bdf8", "--"),
    ("rgb_event_gated", "Ours-Full: FlashVLA (50Hz Gated)", "#a78bfa", "-"),
    ("rgb_event_gated_async5", "Ours-Full Async-5 (10Hz VLM + 50Hz Ev)", "#22c55e", "-"),
]


def load_records(train_dir: Path, eval_dir: Path) -> List[Dict[str, Any]]:
    recs = []
    for key, label, color, ls in DISPLAY_ORDER:
        ep = eval_dir / f"{key}.json"
        if not ep.exists():
            continue
        ev = json.loads(ep.read_text(encoding="utf-8"))
        base_mode = ev.get("mode", key)
        tp = train_dir / base_mode / "train_summary.json"
        tr = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else {}
        recs.append({"key": key, "label": label, "color": color, "ls": ls, "eval": ev, "train": tr})
    return recs


def sync_trackb_media() -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    if TRACKB_VERIFY.exists():
        for p in TRACKB_VERIFY.glob("*.png"):
            shutil.copy2(p, WEB_DIR / f"rssB_{p.name}")
        for p in TRACKB_VERIFY.glob("*.mp4"):
            shutil.copy2(p, WEB_DIR / f"rssB_{p.name}")


def plot_trackA(records: List[Dict[str, Any]]) -> None:
    if not records:
        return
    plt.style.use("dark_background")

    # 1. Track A Speed Sweep
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=160)
    fig.patch.set_facecolor("#0b101b")
    ax.set_facecolor("#0b101b")
    for rec in records:
        sw = rec["eval"].get("speed_sweep", {})
        if not sw:
            continue
        speeds = sorted(float(k) for k in sw.keys())
        srs = [100.0 * sw[f"{s:.2f}"]["success_rate"] for s in speeds]
        lw = 3.0 if "gated" in rec["key"] else 2.2
        ax.plot(speeds, srs, marker="o", linewidth=lw, linestyle=rec["ls"], color=rec["color"], label=rec["label"])
    ax.set_title("Track A (1,200 eps, 50Hz): Grasp SR vs. Speed (32ms Shutter Blur)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Object Velocity (m/s)")
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=7.8, frameon=True, facecolor="#121826", edgecolor="#243047")
    plt.tight_layout()
    fig.savefig(WEB_DIR / "rssA_speed_curve.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Track A Low-Light HDR Sweep
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=160)
    fig.patch.set_facecolor("#0b101b")
    ax.set_facecolor("#0b101b")
    for rec in records:
        lw_map = rec["eval"].get("light_sweep", {})
        if not lw_map:
            continue
        lights = sorted((float(k) for k in lw_map.keys()), reverse=True)
        srs = [100.0 * lw_map[f"{l:.2f}"]["success_rate"] for l in lights]
        xs = np.arange(len(lights))
        lw = 3.0 if "gated" in rec["key"] else 2.2
        ax.plot(xs, srs, marker="s", linewidth=lw, linestyle=rec["ls"], color=rec["color"], label=rec["label"])
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{l:.2f}x" for l in lights])
    ax.set_title("Track A (1,200 eps, 50Hz): Extreme Low-Light HDR Sweep (0.40 m/s)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Illumination Scale (Normal -> Pitch-Dark)")
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=7.8, frameon=True, facecolor="#121826", edgecolor="#243047")
    plt.tight_layout()
    fig.savefig(WEB_DIR / "rssA_light_curve.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Track A 3-Tier Bar Chart
    tiers = ["T1_medium_blur", "T2_highspeed_blur", "T3_highspeed_dark"]
    tier_labels = [
        "T1 Medium Blur\n(0.15–0.35 m/s)",
        "T2 High-Speed Blur\n(0.40–0.72 m/s)",
        "T3 Curved + Dark\n(0.25–0.60 m/s, 0.05x)",
    ]
    fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=160)
    fig.patch.set_facecolor("#0b101b")
    ax.set_facecolor("#0b101b")
    x = np.arange(len(tiers))
    n = max(len(records), 1)
    width = 0.78 / n
    for i, rec in enumerate(records):
        vals = [100.0 * rec["eval"]["tiers"].get(t, {}).get("success_rate", 0.0) for t in tiers]
        offset = (i - (n - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=rec["label"], color=rec["color"], alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels, fontsize=9.2)
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_ylim(0, 132)
    ax.set_title("Track A (1,200 eps, 50Hz): Dynamic Interception Across Difficulty Tiers", fontsize=10.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.22)
    ax.legend(fontsize=7.6, frameon=True, facecolor="#121826", edgecolor="#243047", ncol=2, loc="upper center")
    plt.tight_layout()
    fig.savefig(WEB_DIR / "rssA_tier_bars.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Zero-Privilege SNR Gate Interpretability Plot
    gated = next((r for r in records if r["key"] == "rgb_event_gated"), None)
    if gated is not None:
        lw_map = gated["eval"].get("light_sweep", {})
        lights = sorted((float(k) for k in lw_map.keys()), reverse=True)
        gates = [lw_map[f"{l:.2f}"].get("mean_rgb_gate", float("nan")) for l in lights]
        srs = [100.0 * lw_map[f"{l:.2f}"]["success_rate"] for l in lights]
        errs = [lw_map[f"{l:.2f}"].get("abs_longitudinal_err_mm", float("nan")) for l in lights]
        if lights and not all(np.isnan(gates)):
            fig, ax1 = plt.subplots(figsize=(6.8, 4.1), dpi=160)
            fig.patch.set_facecolor("#0b101b")
            ax1.set_facecolor("#0b101b")
            xs = np.arange(len(lights))
            ax1.plot(xs, gates, marker="D", markersize=8, linewidth=2.8, color="#a78bfa", label="Learned RGB Gate g_rgb")
            ax1.set_ylabel("Mean Learned RGB Gate g_rgb (0=Event, 1=RGB)", color="#a78bfa")
            ax1.set_ylim(0.0, 1.12)
            ax1.set_xticks(xs)
            ax1.set_xticklabels([f"{l:.2f}x" for l in lights])
            ax1.set_xlabel("Illumination Scale (Normal -> Pitch-Dark)")
            ax1.grid(True, alpha=0.22)

            ax2 = ax1.twinx()
            bars = ax2.bar(xs, srs, width=0.38, alpha=0.28, color="#22c55e", label="Closed-Loop Grasp SR (%)")
            for b, sr, er in zip(bars, srs, errs):
                ax2.text(b.get_x() + b.get_width() / 2.0, sr + 2.0, f"{sr:.0f}% ({er:.1f}mm)", ha="center", va="bottom", color="#86efac", fontsize=7.6, fontweight="bold")
            for xi, gi in zip(xs, gates):
                y_off = -15 if gi > 0.7 else 9
                ax1.annotate(f"{gi:.2f}", (xi, gi), textcoords="offset points", xytext=(0, y_off), ha="center", color="#e9d5ff", fontsize=8.8, fontweight="bold")
            ax2.set_ylabel("Closed-Loop Grasp SR (%)", color="#22c55e")
            ax2.set_ylim(0, 114)
            ax1.set_title("Zero-Privilege SNR Reliability Gate g_rgb vs. Illumination Collapse", fontsize=10.5, fontweight="bold")
            plt.tight_layout()
            fig.savefig(WEB_DIR / "rssA_gate_curve.png", bbox_inches="tight")
            plt.close(fig)


def plot_trackB(records: List[Dict[str, Any]]) -> None:
    if not records:
        return
    plt.style.use("dark_background")

    tiers = ["B1_speed_bright", "B2_dir_bright", "B3_motion_dark"]
    tier_labels = [
        "B1 Speed Compare\n('faster / slower', 1.0x)",
        "B2 Direction Compare\n('moving right / left', 1.0x)",
        "B3 Motion-Semantic Dark\n(Speed & Dir @ 0.05x Dark)",
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=160)
    fig.patch.set_facecolor("#0b101b")
    ax.set_facecolor("#0b101b")
    x = np.arange(len(tiers))
    n = max(len(records), 1)
    width = 0.78 / n
    for i, rec in enumerate(records):
        vals = [100.0 * rec["eval"]["tiers"].get(t, {}).get("success_rate", 0.0) for t in tiers]
        offset = (i - (n - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=rec["label"], color=rec["color"], alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels, fontsize=9.0)
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_ylim(0, 90)
    ax.set_title("Track B (Motion-Semantic Multi-Object VLA): Two Visually Identical Gray Cubes", fontsize=10.6, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.22)
    ax.legend(fontsize=7.6, frameon=True, facecolor="#121826", edgecolor="#243047", ncol=2, loc="upper right")
    plt.tight_layout()
    fig.savefig(WEB_DIR / "rssB_motion_vla_bars.png", bbox_inches="tight")
    plt.close(fig)


def plot_stereo() -> None:
    sp = TRACKA_EVAL / "stereo_offset_eval.json"
    if not sp.exists():
        return
    data = json.loads(sp.read_text(encoding="utf-8"))
    ft_p = TRACKA_EVAL / "stereo6cm_ft_eval.json"
    if ft_p.exists():
        data["6.0cm+RigFT"] = json.loads(ft_p.read_text(encoding="utf-8"))
    preferred_order = ["0.0cm", "2.5cm", "2.5cm+Homog", "6.0cm", "6.0cm+Homog", "6.0cm+RigFT"]
    offsets = [k for k in preferred_order if k in data] + [k for k in data.keys() if k not in preferred_order]
    label_map = {
        "0.0cm": "0.0 cm\n(Beamsplitter)",
        "2.5cm": "2.5 cm\n(Raw Zero-Shot)",
        "2.5cm+Homog": "2.5 cm\n(+2D Homog)",
        "6.0cm": "6.0 cm\n(Raw Zero-Shot)",
        "6.0cm+Homog": "6.0 cm\n(+2D Homog)",
        "6.0cm+RigFT": "6.0 cm\n(+135-ep Rig FT)",
    }
    tiers = ["T1_medium_blur", "T2_highspeed_blur", "T3_highspeed_dark"]
    colors = ["#38bdf8", "#a78bfa", "#22c55e"]
    labels = ["T1 Medium Blur", "T2 High-Speed Blur", "T3 High-Speed Dark"]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=160)
    fig.patch.set_facecolor("#0b101b")
    ax.set_facecolor("#0b101b")
    x = np.arange(len(offsets))
    w = 0.25
    for i, (t, col, lab) in enumerate(zip(tiers, colors, labels)):
        vals = [100.0 * data[o]["tiers"][t]["success_rate"] for o in offsets]
        bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.9, color=col, label=lab, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([label_map.get(o, o) for o in offsets], fontsize=8.4)
    ax.set_ylabel("Closed-Loop Grasp SR (%)")
    ax.set_ylim(0, 122)
    ax.set_title("Sim-to-Real Mounting Ablation: Raw Stereo vs. 2D Homography vs. Few-Shot Fixed-Rig Adaptation", fontsize=10.2, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.22)
    ax.legend(fontsize=8.2, frameon=True, facecolor="#121826", edgecolor="#243047", ncol=3, loc="upper center")
    plt.tight_layout()
    fig.savefig(WEB_DIR / "rssA_stereo_ablation.png", bbox_inches="tight")
    plt.close(fig)


def build_html(recsA: List[Dict[str, Any]], recsB: List[Dict[str, Any]]) -> None:
    def _rows_A() -> str:
        out = []
        for r in recsA:
            ev = r["eval"]
            t = ev["tiers"]
            sw = ev.get("speed_sweep", {})
            lw = ev.get("light_sweep", {})
            t1 = 100 * t.get("T1_medium_blur", {}).get("success_rate", 0.0)
            t2 = 100 * t.get("T2_highspeed_blur", {}).get("success_rate", 0.0)
            t3 = 100 * t.get("T3_highspeed_dark", {}).get("success_rate", 0.0)
            avg = (t1 + t2 + t3) / 3.0
            v60 = 100 * sw.get("0.60", {}).get("success_rate", 0.0)
            v70 = 100 * sw.get("0.70", {}).get("success_rate", 0.0)
            d04 = 100 * lw.get("0.04", {}).get("success_rate", 0.0)
            err04 = lw.get("0.04", {}).get("abs_longitudinal_err_mm", float("nan"))
            lat = t.get("T1_medium_blur", {}).get("mean_infer_ms", 0.0)
            g10 = lw.get("1.00", {}).get("mean_rgb_gate", float("nan"))
            g04 = lw.get("0.04", {}).get("mean_rgb_gate", float("nan"))
            gate_txt = f"{g10:.2f} → {g04:.2f}" if not np.isnan(g10) else "—"
            hi = ' style="background:#16243d;font-weight:700;"' if "gated" in r["key"] else ""
            out.append(
                f"<tr{hi}><td>{r['label']}</td><td>{t1:.1f}%</td><td>{t2:.1f}%</td><td>{t3:.1f}%</td>"
                f"<td><b>{avg:.1f}%</b></td><td>{v60:.1f}%</td><td>{v70:.1f}%</td>"
                f"<td>{d04:.1f}% ({err04:.1f}mm)</td><td>{gate_txt}</td><td>{lat:.1f} ms</td></tr>"
            )
        return "\n".join(out)

    def _rows_B() -> str:
        out = []
        for r in recsB:
            t = r["eval"]["tiers"]
            b1 = t.get("B1_speed_bright", {})
            b2 = t.get("B2_dir_bright", {})
            b3 = t.get("B3_motion_dark", {})
            sr1, sm1 = 100 * b1.get("success_rate", 0), 100 * b1.get("semantic_accuracy", 0)
            sr2, sm2 = 100 * b2.get("success_rate", 0), 100 * b2.get("semantic_accuracy", 0)
            sr3, sm3 = 100 * b3.get("success_rate", 0), 100 * b3.get("semantic_accuracy", 0)
            avg_sr = (sr1 + sr2 + sr3) / 3.0
            avg_sm = (sm1 + sm2 + sm3) / 3.0
            wr = 100 * (b1.get("wrong_object_rate", 0) + b2.get("wrong_object_rate", 0) + b3.get("wrong_object_rate", 0)) / 3.0
            lat = b1.get("mean_infer_ms", 0.0)
            hi = ' style="background:#16243d;font-weight:700;"' if "gated" in r["key"] else ""
            out.append(
                f"<tr{hi}><td>{r['label']}</td><td>{sr1:.1f}% (Sem {sm1:.0f}%)</td>"
                f"<td>{sr2:.1f}% (Sem {sm2:.0f}%)</td><td>{sr3:.1f}% (Sem {sm3:.0f}%)</td>"
                f"<td><b>{avg_sr:.1f}%</b></td><td><b>{avg_sm:.1f}%</b></td><td>{wr:.1f}%</td><td>{lat:.1f} ms</td></tr>"
            )
        return "\n".join(out)

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>FlashVLA — RSS 2027 Unified Benchmark</title>
<style>
body{{background:#0b101b;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;margin:0;padding:28px;line-height:1.5}}
h1,h2,h3{{color:#f8fafc;margin-top:24px}}
.badge{{display:inline-block;background:#1e293b;border:1px solid #334155;color:#a78bfa;padding:4px 10px;border-radius:999px;font-size:12px;margin-right:8px}}
.card{{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:18px;margin:16px 0}}
table{{width:100%;border-collapse:collapse;font-size:13.5px;margin-top:8px}}
th,td{{padding:9px 10px;border-bottom:1px solid #1f2937;text-align:center}}
th:first-child,td:first-child{{text-align:left}}
th{{background:#162032;color:#cbd5e1}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}}
.grid3{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}}
img,video{{width:100%;border-radius:8px;border:1px solid #243047}}
.sub{{color:#94a3b8;font-size:13px}}
</style></head><body>
<div>
  <span class="badge">RSS 2027 Sprint</span>
  <span class="badge">50 Hz Prophesee EVK4 + SigLIP VLA</span>
  <span class="badge">Zero-Privilege SNR Gate (0.97 → 0.11)</span>
  <span class="badge">Track A (1,200 eps) + Track B Motion-VLA (800 eps)</span>
</div>
<h1>FlashVLA: Reliability-Gated Asynchronous Event-VLA for High-Speed & Low-Light Manipulation</h1>
<p class="sub">Unified Closed-Loop MuJoCo Benchmark (Franka FR3-compatible, 500 Hz physics, 32 ms linear shutter blur, 120 dB HDR EVK4 events).</p>

<div class="card">
  <h2>1. Track A — High-Speed Dynamic Interception & Extreme Low-Light (1,200 eps, 50 Hz)</h2>
  <table>
    <thead><tr><th>Method</th><th>T1 Med-Blur</th><th>T2 High-Spd</th><th>T3 Dark</th><th>Avg SR</th><th>0.60 m/s</th><th>0.70 m/s</th><th>0.04x Dark (|err|)</th><th>g_rgb (1x→0.04x)</th><th>Latency</th></tr></thead>
    <tbody>{_rows_A()}</tbody>
  </table>
  <div class="grid2" style="margin-top:16px">
    <img src="rssA_tier_bars.png" alt="Track A Tiers">
    <img src="rssA_gate_curve.png" alt="Zero-Privilege SNR Gate">
    <img src="rssA_speed_curve.png" alt="Track A Speed Sweep">
    <img src="rssA_light_curve.png" alt="Track A Light Sweep">
  </div>
</div>

<div class="card">
  <h2>2. Track B — Motion-Semantic Multi-Object VLA (Two Visually Identical Gray Cubes, 800 eps)</h2>
  <p class="sub">Two identical neutral-gray cubes on randomized X-lanes distinguished <b>purely by motion</b> via language instructions ("catch the faster/slower moving block", "grasp the block moving right/left"). Evaluated over 90 episodes/model (30 eps × 3 tiers).</p>
  <table>
    <thead><tr><th>Method</th><th>B1 Speed Compare</th><th>B2 Dir Compare</th><th>B3 Motion Dark (0.05x)</th><th>Avg SR</th><th>Avg SemAcc</th><th>WrongObj</th><th>Latency</th></tr></thead>
    <tbody>{_rows_B()}</tbody>
  </table>
  <div style="margin-top:16px;max-width:920px"><img src="rssB_motion_vla_bars.png" alt="Track B Motion-VLA"></div>
  <h3>Track B Sensor Diagnostics (Static RGB Indistinguishable vs. Crisp EVK4 Velocity/Polarity)</h3>
  <div class="grid3">
    <img src="rssB_snapshot_B1_speed_bright.png" alt="B1 Speed">
    <img src="rssB_snapshot_B2_dir_bright.png" alt="B2 Dir">
    <img src="rssB_snapshot_B3_motion_dark.png" alt="B3 Dark">
  </div>
  <h3>Track B Closed-Loop Rollout Videos (Ours-Full vs. Baselines)</h3>
  <div class="grid3">
    <div><p class="sub">Ours-Full (B1 Speed)</p><video src="policy_rssB_rgb_event_gated_B1_speed_bright.mp4" controls loop muted></video></div>
    <div><p class="sub">Ours-Full (B2 Dir)</p><video src="policy_rssB_rgb_event_gated_B2_dir_bright.mp4" controls loop muted></video></div>
    <div><p class="sub">Ours-Full (B3 Dark 0.05x)</p><video src="policy_rssB_rgb_event_gated_B3_motion_dark.mp4" controls loop muted></video></div>
  </div>
</div>

<div class="card">
  <h2>3. Sim-to-Real Hardware Mounting Ablation (EVK4-RGB Stereo Offset & Recovery)</h2>
  <div class="grid2">
    <img src="rssA_stereo_ablation.png" alt="Stereo Offset Ablation">
    <div>
      <p><b>Key 3D Geometry Finding for Franka FR3 + Prophesee EVK4 Deployment:</b></p>
      <ul>
        <li><b>0.0 cm (Optical Beamsplitter Upper Bound):</b> <b>88.3%</b> Avg SR (T1 100%, T2 85%, T3 80%; |err| = 2.4–11.2 mm).</li>
        <li><b>Uncalibrated Zero-Shot Stereo (2.5 cm / 6.0 cm):</b> Drops to <b>21.7%</b> / <b>1.7%</b> Avg SR due to lateral parallax bias.</li>
        <li><b>2D Tabletop Homography (1.1 ms, INTER_NEAREST):</b> Aligns tabletop pixels (L1 diff 12.1 → 1.4, 2.5 cm T1 |err| = 3.8 mm), <b>yet fails closed-loop grasping (~1.7%)</b> because aligning z=0.025 m induces opposing 3D out-of-plane parallax on the descending robot arm/gripper (z=0.10–0.30 m).</li>
        <li><b>6.0 cm + Few-Shot Fixed-Rig Fine-Tuning (135 eps, 3.7 min):</b> Recovers <b>81.7% Avg SR</b> (<b>T1 100%, T2 75%, T3 70%</b>; |err| = 4.3–8.0 mm; Gate 0.96 → 0.11) — <b>92.5% of beamsplitter performance with zero optical beamsplitter!</b></li>
      </ul>
    </div>
  </div>
</div>
</body></html>"""
    (WEB_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"[Dashboard] Updated RSS 2027 dashboard at {WEB_DIR / 'index.html'}")


def main() -> None:
    sync_trackb_media()
    recsA = load_records(TRACKA_TRAIN, TRACKA_EVAL)
    recsB = load_records(TRACKB_TRAIN, TRACKB_EVAL)
    plot_trackA(recsA)
    plot_trackB(recsB)
    plot_stereo()
    build_html(recsA, recsB)


if __name__ == "__main__":
    main()
