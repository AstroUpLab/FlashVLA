"""Generate publication-grade ICML 2027 figures for FlashVLA."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_ICML = ROOT / "outputs" / "eval_icml_trackA"
EVAL_RSS = ROOT / "outputs" / "eval_rss_trackA"
OUT_DIR = ROOT / "outputs" / "icml_figures"
WEB_DIR = ROOT / "outputs" / "sim_verify"


def _setup_style() -> None:
    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#334155"})


def plot_async_pareto() -> None:
    ks = [1, 2, 5, 10, 20]
    t1s, t2s, t3s, avgs, lats = [], [], [], [], []
    for k in ks:
        p = EVAL_ICML / f"async_pareto_K{k}.json"
        if not p.exists():
            return
        d = json.loads(p.read_text())["tiers"]
        v1 = 100 * d["T1_medium_blur"]["success_rate"]
        v2 = 100 * d["T2_highspeed_blur"]["success_rate"]
        v3 = 100 * d["T3_highspeed_dark"]["success_rate"]
        t1s.append(v1)
        t2s.append(v2)
        t3s.append(v3)
        avgs.append((v1 + v2 + v3) / 3.0)
        lats.append(
            (d["T1_medium_blur"]["mean_infer_ms"] + d["T2_highspeed_blur"]["mean_infer_ms"] + d["T3_highspeed_dark"]["mean_infer_ms"]) / 3.0
        )

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=160)
    fig.patch.set_facecolor("#0b101b")
    ax.set_facecolor("#0b101b")
    xs = np.arange(len(ks))
    ax.plot(xs, avgs, marker="o", linewidth=3.0, color="#22c55e", label="3-Tier Mean SR (%)")
    ax.plot(xs, t1s, marker="^", linewidth=1.8, linestyle="--", color="#38bdf8", label="T1 Medium Blur (1.0x)")
    ax.plot(xs, t2s, marker="s", linewidth=1.8, linestyle="-.", color="#a78bfa", label="T2 High-Speed (<=0.72 m/s)")
    ax.plot(xs, t3s, marker="D", linewidth=2.0, linestyle=":", color="#f59e0b", label="T3 Curved+Dark (0.05x, g=0.12)")
    for xi, av, lt in zip(xs, avgs, lats):
        ax.annotate(f"{av:.1f}%\n({lt:.1f}ms)", (xi, av), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, color="#86efac", fontweight="bold")
    ax.axvspan(1.6, 2.4, color="#22c55e", alpha=0.12, label="Sweet Spot (K=5: -80% VLM Compute)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"K={k}\n(VLM {50/k:g}Hz)" for k in ks])
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_xlabel("Asynchronous VLM Cache Interval K (Event & Action Expert Fixed @ 50 Hz)")
    ax.set_ylim(-5, 118)
    ax.set_title("Asynchronous Dual-Rate Control: VLM Cache Interval Pareto Sweep", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=7.8, frameon=True, facecolor="#121826", edgecolor="#243047", loc="lower left")
    plt.tight_layout()
    for d_out in (OUT_DIR, WEB_DIR):
        fig.savefig(d_out / "icml_fig1_async_pareto.png", bbox_inches="tight")
    plt.close(fig)


def plot_ablation_matrix() -> None:
    entries = [
        ("flashvla_wiener", "FlashVLA-Wiener\n(Full, Zero-Thresh)", "#22c55e"),
        ("abl_no_gate_calib", "w/o Wiener\nCalibration", "#38bdf8"),
        ("abl_fixed_wiener", "Fixed Scalar\nWiener (No Net)", "#818cf8"),
        ("abl_no_asym_aug", "w/o Asym. RGB\nDegrad. Aug", "#a78bfa"),
        ("abl_symmetric_gate", "Symmetric Gate\n(1-g)Ev + gRGB", "#c084fc"),
        ("abl_1bin_event", "1-Bin Event\n(50Hz, No 5-Bin)", "#fb923c"),
        ("abl_causal_shortcut", "+ Causal\nShortcut", "#ef4444"),
        ("rgb_history_50hz", "RGB-History K=3\n(50Hz Oracle)", "#94a3b8"),
    ]
    labels, avgs, v70s, d04s, cols = [], [], [], [], []
    for fn, lab, col in entries:
        p = EVAL_ICML / f"{fn}.json"
        if not p.exists():
            return
        d = json.loads(p.read_text())
        t = d["tiers"]
        avg = (t["T1_medium_blur"]["success_rate"] + t["T2_highspeed_blur"]["success_rate"] + t["T3_highspeed_dark"]["success_rate"]) / 3.0 * 100
        v70 = d["speed_sweep"]["0.70"]["success_rate"] * 100
        d04 = d["light_sweep"]["0.04"]["success_rate"] * 100
        labels.append(lab)
        avgs.append(avg)
        v70s.append(v70)
        d04s.append(d04)
        cols.append(col)

    fig, ax = plt.subplots(figsize=(10.2, 4.4), dpi=160)
    fig.patch.set_facecolor("#0b101b")
    ax.set_facecolor("#0b101b")
    x = np.arange(len(labels))
    w = 0.26
    b1 = ax.bar(x - w, avgs, width=w * 0.92, color="#22c55e", label="3-Tier Mean SR (%)")
    b2 = ax.bar(x, v70s, width=w * 0.92, color="#a78bfa", label="Extreme Speed (0.70 m/s)")
    b3 = ax.bar(x + w, d04s, width=w * 0.92, color="#38bdf8", label="Pitch-Dark (0.04x)")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title("ICML Component Ablation Matrix (Track A, 1,200 Episodes, 50 Hz)", fontsize=11.0, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.22)
    ax.legend(fontsize=8.5, frameon=True, facecolor="#121826", edgecolor="#243047", ncol=3, loc="upper right")
    plt.tight_layout()
    for d_out in (OUT_DIR, WEB_DIR):
        fig.savefig(d_out / "icml_fig2_ablation_matrix.png", bbox_inches="tight")
    plt.close(fig)


def plot_freq_disentanglement() -> None:
    pairs = [
        ("RGB-History (K=3)", EVAL_ICML / "rgb_history_25hz.json", EVAL_ICML / "rgb_history_50hz.json"),
        ("E-VLA Adapter", EVAL_RSS / "evla_adapter.json", EVAL_ICML / "evla_adapter_50hz.json"),
        ("PUMA (RGB+Flow)", EVAL_RSS / "rgb_flow.json", EVAL_ICML / "rgb_flow_50hz.json"),
        ("FlashVLA-Wiener\n(Ours)", None, EVAL_ICML / "flashvla_wiener.json"),
    ]
    names, avg25, avg50, v70_25, v70_50 = [], [], [], [], []
    for nm, p25, p50 in pairs:
        if not p50.exists():
            return
        d50 = json.loads(p50.read_text())
        t50 = d50["tiers"]
        a50 = (t50["T1_medium_blur"]["success_rate"] + t50["T2_highspeed_blur"]["success_rate"] + t50["T3_highspeed_dark"]["success_rate"]) / 3 * 100
        s50 = d50["speed_sweep"]["0.70"]["success_rate"] * 100
        if p25 and p25.exists():
            d25 = json.loads(p25.read_text())
            t25 = d25["tiers"]
            a25 = (t25["T1_medium_blur"]["success_rate"] + t25["T2_highspeed_blur"]["success_rate"] + t25["T3_highspeed_dark"]["success_rate"]) / 3 * 100
            s25 = d25["speed_sweep"]["0.70"]["success_rate"] * 100
        else:
            a25, s25 = np.nan, np.nan
        names.append(nm)
        avg25.append(a25)
        avg50.append(a50)
        v70_25.append(s25)
        v70_50.append(s50)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=160)
    fig.patch.set_facecolor("#0b101b")
    x = np.arange(len(names))
    w = 0.34
    for ax, v25, v50, title in [
        (axes[0], avg25, avg50, "3-Tier Mean SR: 25 Hz vs. Oracle 50 Hz"),
        (axes[1], v70_25, v70_50, "Extreme Speed (0.70 m/s): 25 Hz vs. Oracle 50 Hz"),
    ]:
        ax.set_facecolor("#0b101b")
        for i in range(len(names)):
            if not np.isnan(v25[i]):
                b1 = ax.bar(x[i] - w / 2, v25[i], width=w * 0.9, color="#64748b", label="25 Hz (Native RGB)" if i == 0 else "")
                ax.text(x[i] - w / 2, v25[i] + 1.8, f"{v25[i]:.1f}%", ha="center", va="bottom", fontsize=7.8)
            col50 = "#22c55e" if i == len(names) - 1 else "#a78bfa"
            xpos = x[i] + w / 2 if not np.isnan(v25[i]) else x[i]
            ax.bar(xpos, v50[i], width=w * 0.9, color=col50, label=("50 Hz Replanning" if i == 0 else ("FlashVLA-Wiener (50 Hz)" if i == len(names) - 1 else "")))
            ax.text(xpos, v50[i] + 1.8, f"{v50[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8.4)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Grasp Success Rate (%)")
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.22)
        ax.legend(fontsize=7.8, frameon=True, facecolor="#121826", edgecolor="#243047", loc="upper left")
    plt.tight_layout()
    for d_out in (OUT_DIR, WEB_DIR):
        fig.savefig(d_out / "icml_fig3_freq_disentangle.png", bbox_inches="tight")
    plt.close(fig)


def plot_trackC_shock() -> None:
    p = EVAL_ICML / "trackC_light_shock.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    tr = d.get("flashvla_wiener_tgcmr", d.get("flashvla_wiener", {})).get("traces", {}).get("C2_strobe_hdr", [])
    if not tr:
        return
    ts = [r["time_s"] for r in tr[:55]]
    ls = [r["light_scale"] for r in tr[:55]]
    gs = [r["g_rgb"] for r in tr[:55]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=160)
    fig.patch.set_facecolor("#0b101b")
    ax1.set_facecolor("#0b101b")
    ax1.step(ts, ls, where="post", color="#f59e0b", linewidth=2.0, linestyle="--", label="Illumination Scale L(t)")
    ax1.plot(ts, gs, color="#a78bfa", linewidth=2.5, marker=".", markersize=4, label="Online Wiener Gate g_rgb(t)")
    ax1.set_xlabel("Episode Time (s) @ 50 Hz Control")
    ax1.set_ylabel("Normalized Value [0, 1]")
    ax1.set_ylim(-0.05, 1.15)
    ax1.set_title("Online Zero-Privilege Gate Tracking Under 6.25 Hz Strobe", fontsize=10.0, fontweight="bold")
    ax1.grid(True, alpha=0.22)
    ax1.legend(fontsize=8.0, frameon=True, facecolor="#121826", edgecolor="#243047", loc="lower right")

    # Right panel: C2 Strobe & C3 Flash SR comparison
    ax2.set_facecolor("#0b101b")
    m_keys = [
        ("rgb_only_25hz", "RGB-Only", "#94a3b8"),
        ("rgb_history_25hz", "RGB-Hist", "#64748b"),
        ("rgb_flow_25hz", "PUMA\n(Flow)", "#fb923c"),
        ("event_only", "Event-Only\n(No CMR)", "#ef4444"),
        ("flashvla_wiener", "FlashVLA\n(No CMR)", "#38bdf8"),
        ("flashvla_wiener_tgcmr_glide", "FlashVLA\n+TG-CMR", "#22c55e"),
    ]
    xs = np.arange(len(m_keys))
    w = 0.36
    c2_vals, c3_vals, xlabs = [], [], []
    for k, lb, _ in m_keys:
        pr = d.get(k, {}).get("protocols", {})
        c2_vals.append(100 * pr.get("C2_strobe_hdr", {}).get("success_rate", 0.0))
        c3_vals.append(100 * pr.get("C3_dark_to_flash", {}).get("success_rate", 0.0))
        xlabs.append(lb)
    b1 = ax2.bar(xs - w / 2, c2_vals, width=w * 0.9, color="#a78bfa", label="C2: 6.25 Hz Strobe (1.0x<->0.04x)")
    b2 = ax2.bar(xs + w / 2, c3_vals, width=w * 0.9, color="#22c55e", label="C3: Dark-to-Flash (0.04x->1.0x)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.4)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(xlabs, fontsize=8.0)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Zero-Shot Grasp SR (%)")
    ax2.set_title("Track C: Zero-Shot Strobe & Flash Lighting Shocks", fontsize=10.0, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.22)
    ax2.legend(fontsize=7.8, frameon=True, facecolor="#121826", edgecolor="#243047", loc="upper left")
    plt.tight_layout()
    for d_out in (OUT_DIR, WEB_DIR):
        fig.savefig(d_out / "icml_fig4_trackC_shock.png", bbox_inches="tight")
    plt.close(fig)


def plot_trackD_3d_ramp() -> None:
    ep = ROOT / "outputs" / "eval_icml_trackD"
    if not (ep / "rgb_event_gated.json").exists():
        return
    entries = [
        ("rgb_only", "B0: RGB-Only (25Hz)", "#94a3b8"),
        ("rgb_flow", "C1: PUMA (25Hz RGB+Flow)", "#fb923c"),
        ("evla_adapter", "C2: E-VLA (25Hz Adapter)", "#f472b6"),
        ("event_only", "B2: Event-Only (50Hz EVK4)", "#ef4444"),
        ("rgb_event_gated_async5", "FlashVLA-Wiener Async-5", "#22c55e"),
        ("rgb_event_gated", "FlashVLA-Wiener (50Hz)", "#a78bfa"),
    ]
    tiers = ["D1_ramp_3d_bright", "D2_ramp_3d_fast", "D3_ramp_3d_dark"]
    tier_labels = [
        "D1: 3D Gravity Ramp\n(Bright 1.0x)",
        "D2: 3D Gravity Ramp Fast\n(High-Speed <=0.72 m/s)",
        "D3: 3D Gravity Ramp Dark\n(Pitch-Dark 0.05x)",
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=160)
    fig.patch.set_facecolor("#0b101b")
    ax.set_facecolor("#0b101b")
    x = np.arange(len(tiers))
    n = len(entries)
    w = 0.78 / n
    for i, (fn, lab, col) in enumerate(entries):
        p = ep / f"{fn}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())["tiers"]
        vals = [100 * d[t]["success_rate"] for t in tiers]
        off = (i - (n - 1) / 2.0) * w
        bars = ax.bar(x + off, vals, width=w * 0.92, color=col, label=lab, alpha=0.93)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels, fontsize=9.0)
    ax.set_ylabel("Closed-Loop 3D Grasp SR (%)")
    ax.set_ylim(0, 118)
    ax.set_title("Track D: 3D Non-Planar 10-deg Gravity-Accelerated Ramp Interception (800 eps)", fontsize=10.4, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.22)
    ax.legend(fontsize=7.8, frameon=True, facecolor="#121826", edgecolor="#243047", ncol=2, loc="upper center")
    plt.tight_layout()
    for d_out in (OUT_DIR, WEB_DIR):
        fig.savefig(d_out / "icml_fig5_trackD_3d_ramp.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()
    plot_async_pareto()
    plot_ablation_matrix()
    plot_freq_disentanglement()
    plot_trackC_shock()
    plot_trackD_3d_ramp()
    print(f"Generated ICML 2027 figures in {OUT_DIR} and synced to {WEB_DIR}")


if __name__ == "__main__":
    main()
