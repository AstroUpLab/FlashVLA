"""Aggregate trained EventFlowVLA results, generate comparison plots, and update showcase webpage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "outputs" / "sim_verify"

DISPLAY_ORDER = [
    ("rgb_only", "B0: RGB-Only", "#94a3b8", "--"),
    ("rgb_history", "B1: RGB-History (K=3)", "#f59e0b", "-."),
    ("event_only", "B2: Event-Only", "#ef4444", ":"),
    ("rgb_event_vlm", "Ours-A: RGB+Event (Spatial Co-Bind)", "#38bdf8", "-"),
    ("rgb_event_expert", "Ours-B: RGB+Event (Lang-Routed Expert)", "#a78bfa", "-"),
    ("rgb_event_expert_async4", "Ours-B Async (VLM 1/4 Rate)", "#22c55e", "--"),
]


def load_results(train_dir: Path, eval_dir: Path) -> List[Dict[str, Any]]:
    records = []
    for key, label, color, ls in DISPLAY_ORDER:
        eval_p = eval_dir / f"{key}.json"
        if not eval_p.exists():
            continue
        with open(eval_p, "r", encoding="utf-8") as f:
            ev = json.load(f)
        base_mode = ev.get("mode", key)
        tr_p = train_dir / base_mode / "train_summary.json"
        tr = json.loads(tr_p.read_text(encoding="utf-8")) if tr_p.exists() else {}
        records.append(
            {
                "key": key,
                "label": label,
                "color": color,
                "ls": ls,
                "eval": ev,
                "train": tr,
            }
        )
    return records


def make_plots(records: List[Dict[str, Any]]) -> None:
    plt.style.use("dark_background")

    # 1. Success Rate vs Object Speed Curve
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    fig.patch.set_facecolor("#0b101b")
    ax.set_facecolor("#0b101b")
    for rec in records:
        sw = rec["eval"].get("speed_sweep", {})
        if not sw:
            continue
        speeds = sorted(float(k) for k in sw.keys())
        srs = [100.0 * sw[f"{s:.2f}"]["success_rate"] for s in speeds]
        ax.plot(
            speeds,
            srs,
            marker="o",
            linewidth=2.3,
            linestyle=rec["ls"],
            color=rec["color"],
            label=rec["label"],
        )
    ax.set_title("Closed-Loop Grasp Success Rate vs. Object Speed (32ms Shutter Blur)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Object Velocity (m/s)")
    ax.set_ylabel("Grasp Success Rate (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=8.3, frameon=True, facecolor="#121826", edgecolor="#243047")
    plt.tight_layout()
    fig.savefig(WEB_DIR / "eval_success_vs_speed.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Tier Comparison Grouped Bar Chart (L1 / L2 / L3)
    tiers = ["L1_slow_clean", "L2_fast_blur", "L3_accel_dark"]
    tier_labels = ["L1 Slow Clean\n(0.10 m/s)", "L2 Fast Blur\n(0.33 m/s, 32ms)", "L3 Curved + Dark\n(0.23 m/s, 0.18x)"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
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
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.8,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#e6edf7",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels, fontsize=9.5)
    ax.set_ylabel("Grasp Success Rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Closed-Loop Grasp Success Across Difficulty Tiers (V2 Spatial Keypoint VLA)", fontsize=11.0, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.2)
    ax.legend(fontsize=8.0, frameon=True, facecolor="#121826", edgecolor="#243047", ncol=2)
    plt.tight_layout()
    fig.savefig(WEB_DIR / "eval_tier_comparison.png", bbox_inches="tight")
    plt.close(fig)


def inject_into_html(records: List[Dict[str, Any]]) -> None:
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        return
    html = html_path.read_text(encoding="utf-8")

    rows_html = []
    video_cards = []
    for rec in records:
        ev = rec["eval"]
        tr = rec["train"]
        probe = tr.get("probe_metrics", {})
        t1 = ev["tiers"].get("L1_slow_clean", {})
        t2 = ev["tiers"].get("L2_fast_blur", {})
        t3 = ev["tiers"].get("L3_accel_dark", {})
        avg_sr = 100.0 * np.mean([t1.get("success_rate", 0), t2.get("success_rate", 0), t3.get("success_rate", 0)])
        sem_acc = 100.0 * np.mean(
            [t1.get("semantic_accuracy", 0), t2.get("semantic_accuracy", 0), t3.get("semantic_accuracy", 0)]
        )
        lag_l2 = t2.get("mean_longitudinal_err_mm", float("nan"))
        abs_l2 = t2.get("abs_longitudinal_err_mm", float("nan"))
        infer_ms = t2.get("mean_infer_ms", 0.0)
        rmse = probe.get("vel_probe_rmse_mps", float("nan"))
        r2 = probe.get("vel_probe_r2", float("nan"))

        rows_html.append(
            f"<tr>"
            f"<td><strong style='color:{rec['color']}'>{rec['label']}</strong></td>"
            f"<td>{100*t1.get('success_rate',0):.1f}%</td>"
            f"<td><strong>{100*t2.get('success_rate',0):.1f}%</strong></td>"
            f"<td><strong>{100*t3.get('success_rate',0):.1f}%</strong></td>"
            f"<td><strong>{avg_sr:.1f}%</strong></td>"
            f"<td>{sem_acc:.1f}%</td>"
            f"<td>{lag_l2:+.1f} / {abs_l2:.1f} mm</td>"
            f"<td>{rmse:.3f} m/s (R²={r2:.2f})</td>"
            f"<td>{infer_ms:.1f} ms</td>"
            f"</tr>"
        )

        vid_l2 = WEB_DIR / f"policy_{rec['key']}_L2_fast_blur.mp4"
        if vid_l2.exists():
            video_cards.append(
                f"<div class='snapshot-card'>"
                f"<div class='snapshot-card-head'><span style='color:{rec['color']}'>{rec['label']}</span>"
                f"<span style='font-size:12px;color:var(--muted)'>L2 SR={100*t2.get('success_rate',0):.0f}%</span></div>"
                f"<video controls autoplay loop muted playsinline src='policy_{rec['key']}_L2_fast_blur.mp4' style='border-radius:8px;'></video>"
                f"</div>"
            )

    vid_section = ""
    if video_cards:
        vid_section = f"""
      <h3 style="margin:22px 0 10px; font-size:16px;">闭环策略 Rollout 视频对比（同一条 L2 高速模糊测试轨迹：左 Physical RGB / 右 Event Time-Surface）</h3>
      <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px;">
        {"".join(video_cards)}
      </div>"""

    results_block = f"""<!-- RESULTS_SECTION_START -->
    <section id="live-results">
      <div class="sec-header">
        <div>
          <h2 class="sec-title">4. V2 实测闭环对比结果（600 条专家数据 · 14×14 空间关键点绑定 · 相对动作块）</h2>
          <p class="sec-desc">所有模型共享完全一致的高分辨率 14×14 空间编码器、语言条件 Spatial Soft-Argmax 关键点绑定与 Flow Matching 动作专家（每档 20 条 + 速度扫频每档 12 条，10 Hz 重规划）。</p>
        </div>
      </div>

      <div style="overflow-x:auto; margin-bottom: 18px;">
        <table>
          <thead>
            <tr>
              <th>模型变体</th>
              <th>L1 慢速</th>
              <th>L2 高速模糊</th>
              <th>L3 变速暗光</th>
              <th>三档均值 SR</th>
              <th>语义命中率</th>
              <th>L2 滞后/绝对误差</th>
              <th>冻结速度线性探针</th>
              <th>推理延迟</th>
            </tr>
          </thead>
          <tbody>
            {"".join(rows_html)}
          </tbody>
        </table>
      </div>

      <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px;">
        <div class="snapshot-card">
          <div class="snapshot-card-head"><span>三档闭环成功率对比（L1 / L2 / L3）</span></div>
          <img src="eval_tier_comparison.png" alt="Tier comparison" onclick="openLightbox(this.src)" />
        </div>
        <div class="snapshot-card">
          <div class="snapshot-card-head"><span>成功率 vs 物体速度扫频曲线（32ms 模糊）</span></div>
          <img src="eval_success_vs_speed.png" alt="Speed sweep" onclick="openLightbox(this.src)" />
        </div>
      </div>{vid_section}
    </section>
    <!-- RESULTS_SECTION_END -->"""

    start_marker = "<!-- RESULTS_SECTION_START -->"
    end_marker = "<!-- RESULTS_SECTION_END -->"
    if start_marker in html and end_marker in html:
        pre = html.split(start_marker)[0]
        post = html.split(end_marker)[1]
        html = pre + results_block + post
    else:
        html = html.replace("<footer>", results_block + "\n\n    <footer>")

    html_path.write_text(html, encoding="utf-8")
    print(f"Updated dashboard HTML with {len(records)} evaluated models: {html_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=str, default=str(ROOT / "outputs" / "train_v2"))
    parser.add_argument("--eval-dir", type=str, default=str(ROOT / "outputs" / "eval_v2"))
    args = parser.parse_args()

    records = load_results(Path(args.train_dir), Path(args.eval_dir))
    if not records:
        print("No evaluation JSONs found yet.")
        return
    make_plots(records)
    inject_into_html(records)


if __name__ == "__main__":
    main()
