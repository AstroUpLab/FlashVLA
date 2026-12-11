"""Evaluate EVK4-to-RGB Stereo Baseline Sensitivity & 2D Tabletop Homography Recovery.

Tests a trained policy under:
  - 0.0 cm (co-located / beamsplitter)
  - 2.5 cm & 6.0 cm uncalibrated zero-shot stereo offsets
  - 2.5 cm & 6.0 cm with 2D tabletop homography rectification (cv2.warpPerspective, ~0.2 ms)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import yaml

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.evaluate_closed_loop import evaluate_policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "sim_highspeed_50hz.yaml"))
    parser.add_argument("--offsets-cm", type=float, nargs="+", default=[0.0, 2.5, 6.0])
    parser.add_argument("--episodes-per-tier", type=int, default=20)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--include-homography", action="store_true", default=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_p = Path(args.out_json)
    all_res = json.loads(out_p.read_text(encoding="utf-8")) if (out_p.exists() and not args.force) else {}
    base_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    run_plan = []
    for off_cm in args.offsets_cm:
        run_plan.append((f"{off_cm:.1f}cm", off_cm, False))
        if args.include_homography and off_cm > 1e-6:
            run_plan.append((f"{off_cm:.1f}cm+Homog", off_cm, True))

    for key, off_cm, use_homog in run_plan:
        if key in all_res and not args.force:
            print(f"[Skip] Already evaluated {key}", flush=True)
            continue
        cfg_copy = yaml.safe_load(yaml.safe_dump(base_cfg))
        cfg_copy["cameras"]["event_stereo_offset_m"] = [0.0, float(off_cm) / 100.0, 0.0]
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
            yaml.safe_dump(cfg_copy, tf)
            tmp_cfg_path = tf.name
        mode_tag = " + 2D Tabletop Homography" if use_homog else " (Uncalibrated Zero-Shot)"
        print(f"\n=== Evaluating EVK4 Stereo Offset = {off_cm:.1f} cm{mode_tag} ===", flush=True)
        try:
            res = evaluate_policy(
                ckpt_path=Path(args.ckpt),
                config_path=tmp_cfg_path,
                episodes_per_tier=args.episodes_per_tier,
                replan_steps=1,
                flow_samples=4,
                speed_sweep=[],
                light_sweep=[],
                rectify_event_homography=use_homog,
                homography_plane_z=0.025,
                seed=3027,
            )
            all_res[key] = res
        finally:
            os.unlink(tmp_cfg_path)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved stereo offset + homography recovery evaluation to {out_p}", flush=True)


if __name__ == "__main__":
    main()
