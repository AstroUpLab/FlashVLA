"""Build the V3 Track A High-Speed & Extreme Low-Light Event-VLA showcase webpage."""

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
TRACKA_VERIFY = ROOT / "outputs" / "trackA_verify"

DISPLAY_ORDER = [
    ("rgb_only", "B0: RGB-Only", "#94a3b8", "--"),
    ("rgb_history", "B1: RGB-History (K=3)", "#f59e0b", "-."),
    ("event_only", "B2: Event-Only (EVK4)", "#ef4444", "-"),
    ("rgb_event_vlm", "Ours-A: RGB+Event (Spatial Fusion)", "#38bdf8", "-"),
    ("rgb_event_expert", "Ours-B: RGB+Event (Action Expert)", "#a78bfa", "-"),
    ("rgb_event_expert_async4", "Ours-B Async (VLM 1/4 Rate)", "#22c55e", "--"),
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


def sync_trackA_media() -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    if not TRACKA_VERIFY.exists():
        return
    for p in TRACKA_VERIFY.glob("*"):
        if p.suffix in (".png", ".mp4"):
            shutil.copy2(p, WEB_DIR / f"trackA_{p.name}")


def make_plots(records: List[Dict[str, Any]]) -> None:
    plt.style.use("dark_background")

    # 1. High-Speed Sweep Curve (0.15 -> 0.70 m/s @ 32ms blur)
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
    ax.set_title("Track A: Grasp Success Rate vs. Object Speed (32ms Shutter Blur)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Object Velocity (m/s)")
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=8.2, frameon=True, facecolor="#121826", edgecolor="#243047")
    plt.tight_layout()
    fig.savefig(WEB_DIR / "trackA_speed_curve.png", bbox_inches="tight")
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
    ax.set_title("Track A: Extreme Low-Light HDR Sweep (v = 0.40 m/s, 32ms Blur)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Illumination Scale (Normal -> Near-Dark)")
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=8.2, frameon=True, facecolor="#121826", edgecolor="#243047")
    plt.tight_layout()
    fig.savefig(WEB_DIR / "trackA_light_curve.png", bbox_inches="tight")
    plt.close(fig)

    # 3. 3-Tier Bar Chart (T1 / T2 / T3)
    tiers = ["T1_medium_blur", "T2_highspeed_blur", "T3_highspeed_dark"]
    tier_labels = [
        "T1 Medium Blur\n(0.15–0.32 m/s)",
        "T2 High-Speed Blur\n(0.35–0.65 m/s)",
        "T3 Curved + Dark\n(0.25–0.55 m/s, 0.06x)",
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
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels, fontsize=9.5)
    ax.set_ylabel("Closed-Loop Grasp Success Rate (%)")
    ax.set_ylim(0, 114)
    ax.set_title("Track A: Closed-Loop Dynamic Interception Success Across Tiers", fontsize=11.2, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.22)
    ax.legend(fontsize=8.0, frameon=True, facecolor="#121826", edgecolor="#243047", ncol=2)
    plt.tight_layout()
    fig.savefig(WEB_DIR / "trackA_tier_bars.png", bbox_inches="tight")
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
        rows.append(
            f"<tr>"
            f"<td><strong style='color:{rec['color']}'>{rec['label']}</strong></td>"
            f"<td>{100*t1.get('success_rate',0):.1f}%</td>"
            f"<td><strong>{100*t2.get('success_rate',0):.1f}%</strong></td>"
            f"<td><strong>{100*t3.get('success_rate',0):.1f}%</strong></td>"
            f"<td><strong>{avg_sr:.1f}%</strong></td>"
            f"<td>{lag_t2:+.1f} / {abs_t2:.1f} mm</td>"
            f"<td>{rmse:.3f} m/s (R²={r2:.2f})</td>"
            f"<td>{infer_ms:.1f} ms</td>"
            f"</tr>"
        )
        for tier_key, tier_title in [("T2_highspeed_blur", "T2 高速模糊"), ("T3_highspeed_dark", "T3 极端暗光 0.06×")]:
            vfile = WEB_DIR / f"trackA_policy_{rec['key']}_{tier_key}.mp4"
            if vfile.exists():
                sr_val = 100.0 * ev["tiers"].get(tier_key, {}).get("success_rate", 0.0)
                vid_cards.append(
                    f"<div class='card-sub'>"
                    f"<div class='card-sub-head'><span style='color:{rec['color']}'>{rec['label']} · {tier_title}</span>"
                    f"<span class='muted'>SR={sr_val:.0f}%</span></div>"
                    f"<video controls autoplay loop muted playsinline src='{vfile.name}'></video>"
                    f"</div>"
                )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Event-VLA · Track A 高速动态拦截与极端暗光验证看板</title>
  <style>
    :root {{
      --bg:#0b0f17; --card:#121826; --card2:#172033; --border:#243047;
      --text:#e6edf7; --muted:#93a4bd; --accent:#38bdf8; --purple:#a78bfa; --ok:#22c55e;
    }}
    * {{ box-sizing:border-box; }}
    body {{
      margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC",sans-serif;
      background:radial-gradient(1100px 550px at 15% -10%, rgba(56,189,248,.13), transparent 60%),
                 radial-gradient(900px 450px at 90% 0%, rgba(167,139,250,.11), transparent 55%), var(--bg);
      color:var(--text); line-height:1.6;
    }}
    .wrap {{ max-width:1240px; margin:0 auto; padding:26px 20px 64px; }}
    header, section {{ background:var(--card); border:1px solid var(--border); border-radius:16px; padding:24px 26px; margin-bottom:22px; }}
    .badges {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }}
    .badge {{ font-size:12px; font-weight:600; padding:4px 10px; border-radius:999px; border:1px solid var(--border); background:rgba(56,189,248,.10); color:var(--accent); }}
    .badge.ok {{ background:rgba(34,197,94,.12); color:var(--ok); }}
    .badge.purple {{ background:rgba(167,139,250,.12); color:var(--purple); }}
    h1 {{ margin:0 0 8px; font-size:26px; }}
    h2 {{ margin:0 0 6px; font-size:19px; }}
    .muted {{ color:var(--muted); font-size:13.5px; margin:0; }}
    table {{ width:100%; border-collapse:collapse; font-size:14px; margin-top:14px; }}
    th, td {{ text-align:left; padding:11px 12px; border-bottom:1px solid var(--border); }}
    th {{ color:var(--muted); font-size:12px; text-transform:uppercase; background:rgba(255,255,255,.02); }}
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
        <span class="badge ok">V3 Track A · 去颜色 · 高速与极端暗光</span>
        <span class="badge">速度范围 0.15 → 0.70 m/s</span>
        <span class="badge">极端暗光低至 0.04×</span>
        <span class="badge purple">500 Hz 子帧 EVK4 + 14×14 Spatial Keypoint VLA + Temporal Ensembling</span>
      </div>
      <h1>Event-VLA Track A：高速动态拦截与极端低照度验证看板</h1>
      <p class="muted">
        彻底弱化颜色线索（采用中性灰几何块/圆柱），直接检验 Prophesee EVK4 事件流在
        <strong>高速运动模糊（32 ms 快门，最高 0.70 m/s）</strong> 与 <strong>极端低照度（光强 0.04×–0.06×）</strong> 下相对单帧 RGB 和 3 帧 RGB-History 的核心优势。
      </p>
    </header>

    <section>
      <h2>1. 闭环定量对比总表（400 条专家数据 · 7-DoF 含末端速度本体状态 · Temporal Ensembling）</h2>
      <p class="muted">所有变体共享完全一致的 14×14 高分辨率空间关键点绑定与 Flow Matching 动作专家，在未见随机种子下闭环评测（T1/T2/T3 各 20 条 + 速度扫频各 12 条 + 光照扫频各 12 条）。</p>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>模型变体</th>
              <th>T1 中速模糊<br/>(0.15–0.32 m/s)</th>
              <th>T2 高速模糊<br/>(0.35–0.65 m/s)</th>
              <th>T3 变速暗光<br/>(0.06× 光强)</th>
              <th>三档均值 SR</th>
              <th>T2 滞后 / 绝对误差</th>
              <th>冻结速度线性探针</th>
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
          <div class="card-sub-head"><span>高速扫频曲线（0.15 → 0.70 m/s，32ms 快门模糊）</span></div>
          <img src="trackA_speed_curve.png" alt="Speed curve" onclick="openLB(this.src)" />
        </div>
        <div class="card-sub">
          <div class="card-sub-head"><span>极端暗光 HDR 扫频曲线（1.00× → 0.04× @ 0.40 m/s）</span></div>
          <img src="trackA_light_curve.png" alt="Light curve" onclick="openLB(this.src)" />
        </div>
      </div>
      <div class="card-sub" style="margin-top:16px;">
        <div class="card-sub-head"><span>T1 / T2 / T3 三档闭环抓取成功率总览</span></div>
        <img src="trackA_tier_bars.png" alt="Tier bars" onclick="openLB(this.src)" />
      </div>
    </section>

    <section>
      <h2>2. 策略闭环抓取视频对比（同一测试种子：左 Physical RGB / 右 Event Time-Surface）</h2>
      <p class="muted">直接对比各模型在高速模糊（T2）与 0.06× 极暗室（T3）下的真实闭环拦截表现。</p>
      <div class="grid-vid">
        {"".join(vid_cards) if vid_cards else "<p class='muted'>视频生成中，训练评测完成后自动刷新...</p>"}
      </div>
    </section>

    <section>
      <h2>3. Track A 物理传感对比（500 Hz 子帧仿真 · 32 ms 运动模糊 & 0.06× 极暗室）</h2>
      <div class="grid-2">
        <div class="card-sub">
          <div class="card-sub-head"><span>T2 高速运动模糊四联图（0.35–0.65 m/s）</span></div>
          <img src="trackA_snapshot_T2_highspeed_blur.png" alt="T2 snapshot" onclick="openLB(this.src)" />
        </div>
        <div class="card-sub">
          <div class="card-sub-head"><span>T3 极端暗光四联图（光强 0.06×）</span></div>
          <img src="trackA_snapshot_T3_highspeed_dark.png" alt="T3 snapshot" onclick="openLB(this.src)" />
        </div>
      </div>
    </section>

    <footer>Event-VLA V3 Track A Validation Dashboard · Local Server http://127.0.0.1:8765/</footer>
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
    print(f"Updated Track A dashboard with {len(records)} models at {WEB_DIR / 'index.html'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=str, default=str(ROOT / "outputs" / "train_trackA"))
    parser.add_argument("--eval-dir", type=str, default=str(ROOT / "outputs" / "eval_trackA"))
    args = parser.parse_args()

    sync_trackA_media()
    records = load_results(Path(args.train_dir), Path(args.eval_dir))
    if records:
        make_plots(records)
        build_html(records)


if __name__ == "__main__":
    main()
