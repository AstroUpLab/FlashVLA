"""Merge multiple collected dynamic grasping dataset folders into one unified dataset with symlinks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    ep_dir = out_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    merged_episodes: List[Dict[str, Any]] = []
    all_actions = []
    all_states = []
    all_rel_actions = []
    total_attempts = 0

    for in_str in args.inputs:
        in_dir = Path(in_str).resolve()
        meta = json.loads((in_dir / "dataset_meta.json").read_text(encoding="utf-8"))
        total_attempts += int(meta.get("total_attempts", meta["num_episodes"]))

        for ep in meta["episodes"]:
            src_npz = (in_dir / ep["file"]).resolve()
            new_idx = len(merged_episodes)
            new_id = f"ep_{new_idx:06d}"
            dst_npz = ep_dir / f"{new_id}.npz"
            if dst_npz.exists() or dst_npz.is_symlink():
                dst_npz.unlink()
            os.symlink(src_npz, dst_npz)

            d = np.load(src_npz)
            acts = d["action"].astype(np.float32)
            states = d["ee_state"].astype(np.float32)
            all_actions.append(acts)
            all_states.append(states)

            # Compute exact EE-relative chunk stats over horizon H=16
            T = len(acts)
            for t in range(T):
                chunk_idx = [min(t + k, T - 1) for k in range(16)]
                rel = acts[chunk_idx].copy()
                rel[:, :3] -= states[t, :3]
                all_rel_actions.append(rel)

            ep_copy = dict(ep)
            ep_copy["episode_id"] = new_id
            ep_copy["file"] = f"episodes/{new_id}.npz"
            merged_episodes.append(ep_copy)

    cat_a = np.concatenate(all_actions, axis=0)
    cat_s = np.concatenate(all_states, axis=0)
    cat_rel = np.concatenate(all_rel_actions, axis=0)

    first_meta = json.loads((Path(args.inputs[0]).resolve() / "dataset_meta.json").read_text(encoding="utf-8"))
    summary = {
        "num_episodes": len(merged_episodes),
        "total_attempts": total_attempts,
        "expert_success_rate": len(merged_episodes) / max(total_attempts, 1),
        "config_path": first_meta.get("config_path", ""),
        "tiers": first_meta.get("tiers", []),
        "stats": {
            "action_mean": cat_a.mean(axis=0).tolist(),
            "action_std": np.maximum(cat_a.std(axis=0), 1e-4).tolist(),
            "rel_action_mean": cat_rel.mean(axis=0).tolist(),
            "rel_action_std": np.maximum(cat_rel.std(axis=0), 1e-4).tolist(),
            "ee_state_mean": cat_s.mean(axis=0).tolist(),
            "ee_state_std": np.maximum(cat_s.std(axis=0), 1e-4).tolist(),
        },
        "episodes": merged_episodes,
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Merged {len(merged_episodes)} episodes ({len(cat_a)} steps) into {out_dir}\n"
        f"rel_action_mean={[round(x, 4) for x in summary['stats']['rel_action_mean']]}\n"
        f"rel_action_std ={[round(x, 4) for x in summary['stats']['rel_action_std']]}"
    )


if __name__ == "__main__":
    main()
