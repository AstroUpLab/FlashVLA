"""Build the V4 50 Hz High-Frequency + Adaptive Reliability-Gated Event-VLA dashboard."""

from __future__ import annotations

import argparse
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
VERIFY_DIR = ROOT / "outputs" / "trackA_50hz_verify"

DISPLAY_ORDER = [
    ("rgb_only", "B0: RGB-Only (25Hz)", "#94a3b8", "--"),
    ("rgb_history", "B1: RGB-History (K=3)", "#f59e0b", "-."),
    ("rgb_flow", "C1: PUMA-style (RGB+OpticalFlow)", "#fb923c", ":"),
    ("event_only", "B2: Event-Only (50Hz EVK4)", "#ef4444", "-"),
    ("evla_adapter", "C2: E-VLA-style (25Hz Adapter)", "#f472b6", "-."),
    ("rgb_event_vlm", "Ours-Naive: RGB+Event (No Gate)", "#38bdf8", "--"),
    ("rgb_event_gated", "Ours-Full: Reliability-Gated (50Hz)", "#a78bfa", "-"),
    ("rgb_event_gated_async5", "Ours-Full Async (10Hz VLM + 50Hz Event)", "#22c55e", "-"),
]


def load_results(train_dir: Path, eval_dir: Path) -> List[Dict[str, Any]]:
    records = []
    for key, label, color, ls in DISPLAY_ORDER:
        eval_p = eval_dir / f"{key}.json"
        if not eval_p.exists():
            continue
        ev = json.loads(eval_p.read_text(encoding="utf-8"))
        base_mode = ev.get("mode", key)
        tr_p = train_dir / base_mode / "train_summary.json"
        tr = json.loads(tr_p.read_text(encoding="utf-8")) if tr_p.exists() else {}
        records.append({"key": key, "label": label, "color": color, "ls": ls, "eval": ev, "train": tr})
    return records


def sync_media() -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    if not VERIFY_DIR.exists():
        return
    for p in VERIFY_DIR.glob("*"):
        if p.suffix in (".png", ".mp4"):
            shutil.copy2(p, WEB_DIR / f"v4_{p.name}")


def make_plots(records: List[Dict[str, Any]]) -> None:
    plt.style.use("dark_background")

    # 1. 50 Hz High-Speed Sweep Curve (0.15 -> 0.70 m/s @ 32ms blur)
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=150)
    fig.patch.set_facecolor("#0b101b")
    ax.set_facecolor("#0b101b")
    for rec in records:
        sw = rec["eval"].get("speed_sweep", {})
        if not sw:
            continue
        speeds = sorted(float(k) for k in sw.keys())
        srs = [100.0 * sw[f"{s:.2f}"]["success_rate"] for s in speeds]
        ax.plot(speeds, srs, marker="o", linewidth=2.4, linestyle=rec["ls"], color=rec["color"], label=rec["label"])
    ax.set_title("V4 (50Hz): Grasp Success Rate vs. Object Speed (32ms Shutter Blur)", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("Object Velocity (m/s)")
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=8.0, frameon=True, facecolor="#121826", edgecolor="#243047")
    plt.tight_layout()
    fig.savefig(WEB_DIR / "v4_speed_curve.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Extreme Low-Light HDR Sweep Curve (1.0 -> 0.04 @ 0.40 m/s)
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=150)
    fig.patch.set_facecolor("#0b101b")
    ax.set_facecolor("#0b101b")
    for rec in records:
        lw = rec["eval"].get("light_sweep", {})
        if not lw:
            continue
        lights = sorted((float(k) for k in lw.keys()), reverse=True)
        srs = [100.0 * lw[f"{l:.2f}"]["success_rate"] for l in lights]
        xs = np.arange(len(lights))
        ax.plot(xs, srs, marker="s", linewidth=2.4, linestyle=rec["ls"], color=rec["color"], label=rec["label"])
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{l:.2f}x" for l in lights])
    ax.set_title("V4 (50Hz): Extreme Low-Light HDR Sweep (v = 0.40 m/s, 32ms Blur)", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("Illumination Scale (Normal -> Pitch-Dark)")
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=8.0, frameon=True, facecolor="#121826", edgecolor="#243047")
    plt.tight_layout()
    fig.savefig(WEB_DIR / "v4_light_curve.png", bbox_inches="tight")
    plt.close(fig)

    # 3. 3-Tier Bar Chart
    tiers = ["T1_medium_blur", "T2_highspeed_blur", "T3_highspeed_dark"]
    tier_labels = [
        "T1 Medium Blur\n(0.15–0.35 m/s)",
        "T2 High-Speed Blur\n(0.40–0.72 m/s)",
        "T3 Curved + Dark\n(0.25–0.60 m/s, 0.05x)",
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=150)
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
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels, fontsize=9.3)
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_ylim(0, 114)
    ax.set_title("V4 (50Hz): Dynamic Interception Success Across Difficulty Tiers", fontsize=11.0, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.22)
    ax.legend(fontsize=7.8, frameon=True, facecolor="#121826", edgecolor="#243047", ncol=2)
    plt.tight_layout()
    fig.savefig(WEB_DIR / "v4_tier_bars.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Learned Adaptive RGB Gate Interpretability Plot (g_rgb vs Illumination)
    gated_rec = next((r for r in records if r["key"] == "rgb_event_gated"), None)
    if gated_rec is not None:
        lw = gated_rec["eval"].get("light_sweep", {})
        lights = sorted((float(k) for k in lw.keys()), reverse=True)
        gates = [lw[f"{l:.2f}"].get("mean_rgb_gate", float("nan")) for l in lights]
        srs = [100.0 * lw[f"{l:.2f}"]["success_rate"] for l in lights]
        if lights and not all(np.isnan(gates)):
            fig, ax1 = plt.subplots(figsize=(6.8, 4.0), dpi=150)
            fig.patch.set_facecolor("#0b101b")
            ax1.set_facecolor("#0b101b")
            xs = np.arange(len(lights))
            ax1.plot(xs, gates, marker="D", linewidth=2.6, color="#a78bfa", label="Learned RGB Gate g_rgb")
            ax1.set_ylabel("Mean Learned RGB Gate (0 = Pure Event, 1 = Full RGB)", color="#a78bfa")
            ax1.set_ylim(0.0, 1.05)
            ax1.set_xticks(xs)
            ax1.set_xticklabels([f"{l:.2f}x" for l in lights])
            ax1.set_xlabel("Illumination Scale (Normal -> Pitch-Dark)")
            ax1.grid(True, alpha=0.22)

            ax2 = ax1.twinx()
            ax2.bar(xs, srs, width=0.38, alpha=0.28, color="#22c55e", label="Grasp SR (%)")
            ax2.set_ylabel("Closed-Loop Grasp Success Rate (%)", color="#22c55e")
            ax2.set_ylim(0, 108)
            ax1.set_title("Self-Calibrating Reliability Gate g_rgb Under Illumination Collapse", fontsize=10.8, fontweight="bold")
            plt.tight_layout()
            fig.savefig(WEB_DIR / "v4_gate_interpretability.png", bbox_inches="tight")
            plt.close(fig)


def build_html(records: List[Dict[str, Any]]) -> None:
    rows = []
    vid_cards = []
    for rec in records:
        ev = rec["eval"]
        tr = rec["train"]
        pr = tr.get("probe_metrics", {})
        t1 = ev["tiers"].get("T1_medium_blur", {})
        t2 = ev["tiers"].get("T2_highspeed_blur", {})
        t3 = ev["tiers"].get("T3_highspeed_dark", {})
        avg_sr = 100.0 * np.mean([t1.get("success_rate", 0), t2.get("success_rate", 0), t3.get("success_rate", 0)])
        lag_t2 = t2.get("mean_longitudinal_err_mm", float("nan"))
        abs_t2 = t2.get("abs_longitudinal_err_mm", float("nan"))
        infer_ms = t2.get("mean_infer_ms", 0.0)
        rmse = pr.get("vel_probe_rmse_mps", float("nan"))
        r2 = pr.get("vel_probe_r2", float("nan"))
        lw = ev.get("light_sweep", {})
        sr_004 = 100.0 * lw.get("0.04", {}).get("success_rate", float("nan"))
        g_100 = lw.get("1.00", {}).get("mean_rgb_gate", float("nan"))
        g_004 = lw.get("0.04", {}).get("mean_rgb_gate", float("nan"))
        gate_cell = f"{g_100:.2f} → {g_004:.2f}" if not np.isnan(g_100) else "—"

        rows.append(
            f"<tr>"
            f"<td><strong style='color:{rec['color']}'>{rec['label']}</strong></td>"
            f"<td>{100*t1.get('success_rate',0):.1f}%</td>"
            f"<td><strong>{100*t2.get('success_rate',0):.1f}%</strong></td>"
            f"<td><strong>{100*t3.get('success_rate',0):.1f}%</strong></td>"
            f"<td><strong>{avg_sr:.1f}%</strong></td>"
            f"<td>{sr_004:.1f}%</td>"
            f"<td>{gate_cell}</td>"
            f"<td>{lag_t2:+.1f} / {abs_t2:.1f} mm</td>"
            f"<td>{rmse:.3f} (R²={r2:.2f})</td>"
            f"<td><strong>{infer_ms:.1f} ms</strong></td>"
            f"</tr>"
        )
        for tier_key, tier_title in [("T2_highspeed_blur", "T2 高速 0.40–0.72 m/s"), ("T3_highspeed_dark", "T3 极暗 0.05×")]:
            vfile = WEB_DIR / f"v4_policy_{rec['key']}_{tier_key}.mp4"
            if vfile.exists():
                sr_val = 100.0 * ev["tiers"].get(tier_key, {}).get("success_rate", 0.0)
                vid_cards.append(
                    f"<div class='card-sub'>"
                    f"<div class='card-sub-head'><span style='color:{rec['color']}'>{rec['label']} · {tier_title}</span>"
                    f"<span class='muted'>SR={sr_val:.0f}%</span></div>"
                    f"<video controls autoplay loop muted playsinline src='{vfile.name}'></video>"
                    f"</div>"
                )

    gate_plot_html = ""
    if (WEB_DIR / "v4_gate_interpretability.png").exists():
        gate_plot_html = """
        <div class="card-sub">
          <div class="card-sub-head"><span>创新点 1 可解释性：自适应可靠性门控 g_rgb 随照度自动衰减</span></div>
          <img src="v4_gate_interpretability.png" alt="Gate interpretability" onclick="openLB(this.src)" />
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Event-VLA V4 · 50 Hz 高频事件控制 + 自适应可靠性模态门控验证看板</title>
  <style>
    :root {{
      --bg:#0b0f17; --card:#121826; --border:#243047;
      --text:#e6edf7; --muted:#93a4bd; --accent:#38bdf8; --purple:#a78bfa; --ok:#22c55e;
    }}
    * {{ box-sizing:border-box; }}
    body {{
      margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC",sans-serif;
      background:radial-gradient(1100px 550px at 15% -10%, rgba(56,189,248,.13), transparent 60%),
                 radial-gradient(900px 450px at 90% 0%, rgba(167,139,250,.11), transparent 55%), var(--bg);
      color:var(--text); line-height:1.6;
    }}
    .wrap {{ max-width:1280px; margin:0 auto; padding:26px 20px 64px; }}
    header, section {{ background:var(--card); border:1px solid var(--border); border-radius:16px; padding:24px 26px; margin-bottom:22px; }}
    .badges {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }}
    .badge {{ font-size:12px; font-weight:600; padding:4px 10px; border-radius:999px; border:1px solid var(--border); background:rgba(56,189,248,.10); color:var(--accent); }}
    .badge.ok {{ background:rgba(34,197,94,.12); color:var(--ok); }}
    .badge.purple {{ background:rgba(167,139,250,.12); color:var(--purple); }}
    h1 {{ margin:0 0 8px; font-size:26px; }}
    h2 {{ margin:0 0 6px; font-size:19px; }}
    .muted {{ color:var(--muted); font-size:13.5px; margin:0; }}
    table {{ width:100%; border-collapse:collapse; font-size:13.5px; margin-top:14px; }}
    th, td {{ text-align:left; padding:10px 10px; border-bottom:1px solid var(--border); }}
    th {{ color:var(--muted); font-size:11.5px; text-transform:uppercase; background:rgba(255,255,255,.02); }}
    .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(460px, 1fr)); gap:16px; margin-top:16px; }}
    .grid-vid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:14px; margin-top:14px; }}
    .card-sub {{ background:#0b101b; border:1px solid var(--border); border-radius:12px; padding:12px; }}
    .card-sub-head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; font-size:13.5px; font-weight:600; }}
    img, video {{ width:100%; border-radius:8px; display:block; }}
    img {{ cursor:zoom-in; }}
    .lightbox {{ display:none; position:fixed; inset:0; background:rgba(4,7,14,.92); z-index:999; align-items:center; justify-content:center; padding:24px; cursor:zoom-out; }}
    .lightbox.open {{ display:flex; }}
    .lightbox img {{ max-width:96vw; max-height:92vh; }}
    footer {{ text-align:center; color:var(--muted); font-size:12.5px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="badges">
        <span class="badge ok">V4 · 50 Hz 高频事件闭环（20 ms 步长）</span>
        <span class="badge purple">创新点 1：物理质量引导的自适应可靠性门控 g_rgb</span>
        <span class="badge">创新点 2：10 Hz 异步 VLM + 50 Hz 高频 Event Expert</span>
        <span class="badge">速度上限 0.72 m/s · 极端暗光 0.04×</span>
      </div>
      <h1>Event-VLA V4：50 Hz 高频事件拦截与自适应可靠性门控验证看板</h1>
      <p class="muted">
        对齐真实硬件传感频率（<strong>25 Hz 32 ms 快门 RGB + 50 Hz EVK4 连续事件体素</strong>），通过
        <strong>事件锚定残差融合 + 物理质量门控 g_rgb</strong> 解决极暗噪声 RGB 污染，并通过
        <strong>50 Hz 高频闭环 + 异步 10 Hz VLM 缓存</strong> 突破 0.60–0.70 m/s 高速动态抓取瓶颈。
      </p>
    </header>

    <section>
      <h2>1. V4 闭环定量对比总表（400 条 50 Hz 专家数据 · 无本体捷径）</h2>
      <p class="muted">评测协议：T1/T2/T3 各 20 条 + 速度扫频（0.15→0.70 m/s）各 12 条 + 暗光扫频（1.00×→0.04×）各 12 条。</p>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>模型变体</th>
              <th>T1 中速<br/>(0.15–0.35)</th>
              <th>T2 高速<br/>(0.40–0.72)</th>
              <th>T3 极暗<br/>(0.05×光)</th>
              <th>三档均值</th>
              <th>0.04× 极暗<br/>(@0.40 m/s)</th>
              <th>门控 g_rgb<br/>(1.0→0.04×)</th>
              <th>T2 滞后 / 绝对误差</th>
              <th>速度探针 RMSE</th>
              <th>推理延迟</th>
            </tr>
          </thead>
          <tbody>
            {"".join(rows)}
          </tbody>
        </table>
      </div>

      <div class="grid-2">
        <div class="card-sub">
          <div class="card-sub-head"><span>50 Hz 高速扫频曲线（0.15 → 0.70 m/s，32ms 模糊）</span></div>
          <img src="v4_speed_curve.png" alt="Speed curve" onclick="openLB(this.src)" />
        </div>
        <div class="card-sub">
          <div class="card-sub-head"><span>极端暗光 HDR 扫频曲线（1.00× → 0.04× @ 0.40 m/s）</span></div>
          <img src="v4_light_curve.png" alt="Light curve" onclick="openLB(this.src)" />
        </div>
      </div>

      <div class="grid-2">
        <div class="card-sub">
          <div class="card-sub-head"><span>T1 / T2 / T3 三档闭环抓取成功率对比</span></div>
          <img src="v4_tier_bars.png" alt="Tier bars" onclick="openLB(this.src)" />
        </div>
        {gate_plot_html}
      </div>
    </section>

    <section>
      <h2>2. 50 Hz 策略闭环抓取视频对比（左 Physical RGB / 右 Event Time-Surface，0.5× 慢放）</h2>
      <div class="grid-vid">
        {"".join(vid_cards) if vid_cards else "<p class='muted'>训练评测完成后自动刷新...</p>"}
      </div>
    </section>

    <footer>Event-VLA V4 (50 Hz + Reliability Gate) Validation Dashboard · http://127.0.0.1:8765/</footer>
  </div>

  <div id="lb" class="lightbox" onclick="this.classList.remove('open')"><img id="lb-img" src="" /></div>
  <script>
    function openLB(src) {{ document.getElementById('lb-img').src = src; document.getElementById('lb').classList.add('open'); }}
    document.addEventListener('keydown', e => {{ if (e.key === 'Escape') document.getElementById('lb').classList.remove('open'); }});
    document.querySelectorAll('video').forEach(v => v.playbackRate = 0.5);
  </script>
</body>
</html>
"""
    (WEB_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"Updated V4 dashboard with {len(records)} models at {WEB_DIR / 'index.html'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=str, default=str(ROOT / "outputs" / "train_v4_50hz"))
    parser.add_argument("--eval-dir", type=str, default=str(ROOT / "outputs" / "eval_v4_50hz"))
    args = parser.parse_args()

    sync_media()
    records = load_results(Path(args.train_dir), Path(args.eval_dir))
    if records:
        make_plots(records)
        build_html(records)


if __name__ == "__main__":
    main()
