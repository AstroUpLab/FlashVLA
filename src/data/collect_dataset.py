"""Automated Expert Dataset Collector for Event-VLA Dynamic Semantic Grasping.

Collects synchronized multi-modal trajectories using the analytical InterceptExpertPolicy:
- Motion-blurred & lighting-conditioned RGB frames: (T, H, W, 3) uint8
- Polarity-separated 5-bin Spatio-Temporal Event Voxel Grid: (T, 10, H, W) float16
- 3-channel Event Time Surface: (T, 3, H, W) uint8 (scaled 0..255)
- Robot state: ee_state (T, 4) & joint_state (T, 8)
- Action: 4-DoF Cartesian EE target [x, y, z, gripper] (T, 4)
- Ground-truth target object pos & vel (T, 3) for velocity-probe diagnostics
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.sim.dynamic_grasp_env import DynamicSemanticGraspEnv
from src.sim.intercept_expert import InterceptExpertPolicy


def collect_episodes(
    out_dir: Path,
    num_episodes: int,
    tiers: List[str] | None = None,
    config_path: str | None = None,
    seed: int = 1000,
    only_successful: bool = True,
    max_attempts_factor: float = 2.0,
) -> None:
    episodes_dir = out_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)

    env = DynamicSemanticGraspEnv(config_path=config_path, seed=seed)
    if not tiers:
        tiers = list(env.cfg["task"]["tiers"].keys())
    expert = InterceptExpertPolicy()
    rng = np.random.default_rng(seed)

    metadata: List[Dict[str, Any]] = []
    saved = 0
    attempts = 0
    max_attempts = int(num_episodes * max_attempts_factor)

    pbar = tqdm(total=num_episodes, desc="Collecting expert episodes")
    while saved < num_episodes and attempts < max_attempts:
        tier = tiers[attempts % len(tiers)]
        ep_seed = int(rng.integers(0, 2**31 - 1))
        obs, reset_info = env.reset(tier=tier, seed=ep_seed)
        ep_cfg = reset_info["episode_config"]
        expert.reset()

        rgbs = []
        ev_voxels = []
        ev_surfaces = []
        ee_states = []
        joint_states = []
        actions = []
        target_positions = []
        target_velocities = []

        success = False
        for _ in range(env.max_steps):
            action, _phase = expert.act(env)
            t_pos, t_vel = env.get_object_pos_vel(env.target_obj_name)

            rgbs.append(obs["rgb"])
            ev_voxels.append(obs["event_voxel"].astype(np.float16))
            ev_surfaces.append(
                np.clip(np.round(obs["event_time_surface"] * 255.0), 0, 255).astype(np.uint8)
            )
            ee_states.append(obs["ee_state"])
            joint_states.append(obs["joint_state"])
            actions.append(action)
            target_positions.append(t_pos.astype(np.float32))
            target_velocities.append(t_vel.astype(np.float32))

            obs, _reward, terminated, truncated, step_info = env.step(action)
            if terminated or truncated:
                success = bool(step_info["target_lifted"])
                break

        attempts += 1
        if only_successful and not success:
            continue

        ep_id = f"ep_{saved:06d}"
        ep_file = episodes_dir / f"{ep_id}.npz"
        np.savez_compressed(
            ep_file,
            rgb=np.stack(rgbs, axis=0),
            event_voxel=np.stack(ev_voxels, axis=0),
            event_time_surface=np.stack(ev_surfaces, axis=0),
            ee_state=np.stack(ee_states, axis=0),
            joint_state=np.stack(joint_states, axis=0),
            action=np.stack(actions, axis=0),
            target_pos=np.stack(target_positions, axis=0),
            target_vel=np.stack(target_velocities, axis=0),
        )

        metadata.append(
            {
                "episode_id": ep_id,
                "file": f"episodes/{ep_id}.npz",
                "num_steps": len(actions),
                "success": success,
                "seed": ep_seed,
                **ep_cfg,
            }
        )
        saved += 1
        pbar.update(1)

    pbar.close()
    env.close()

    # Compute dataset-wide action, relative-action (H=16), and state normalization statistics
    all_actions = []
    all_rel_actions = []
    all_ee_states = []
    for m in metadata:
        d = np.load(out_dir / m["file"])
        acts = d["action"].astype(np.float32)
        sts = d["ee_state"].astype(np.float32)
        all_actions.append(acts)
        all_ee_states.append(sts)
        T = len(acts)
        for t in range(T):
            chunk_idx = [min(t + k, T - 1) for k in range(16)]
            rel = acts[chunk_idx].copy()
            rel[:, :3] -= sts[t, :3]
            all_rel_actions.append(rel)
    cat_actions = np.concatenate(all_actions, axis=0) if all_actions else np.zeros((1, 4))
    cat_rel = np.concatenate(all_rel_actions, axis=0) if all_rel_actions else np.zeros((1, 4))
    cat_states = np.concatenate(all_ee_states, axis=0) if all_ee_states else np.zeros((1, 7))

    summary = {
        "num_episodes": saved,
        "total_attempts": attempts,
        "expert_success_rate": saved / max(attempts, 1),
        "config_path": str(config_path) if config_path else None,
        "tiers": tiers,
        "stats": {
            "action_mean": cat_actions.mean(axis=0).tolist(),
            "action_std": np.maximum(cat_actions.std(axis=0), 1e-4).tolist(),
            "rel_action_mean": cat_rel.mean(axis=0).tolist(),
            "rel_action_std": np.maximum(cat_rel.std(axis=0), 1e-4).tolist(),
            "ee_state_mean": cat_states.mean(axis=0).tolist(),
            "ee_state_std": np.maximum(cat_states.std(axis=0), 1e-4).tolist(),
        },
        "episodes": metadata,
    }
    with open(out_dir / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"Saved {saved}/{attempts} episodes ({100.0 * saved / max(attempts, 1):.1f}% expert SR) "
        f"to {out_dir.resolve()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect dynamic semantic grasping dataset")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="data/dynamic_grasp_v1")
    parser.add_argument("--num-episodes", type=int, default=300)
    parser.add_argument("--tiers", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    collect_episodes(
        out_dir=Path(args.out_dir),
        num_episodes=args.num_episodes,
        tiers=args.tiers,
        config_path=args.config,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
