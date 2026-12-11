"""Convert an episode-.npz dataset into contiguous zero-RAM-overhead NumPy memmap arrays.

Uses multi-process parallel workers to decode .npz + downsample event voxels + compute 25 Hz
dense Farneback optical flow (~8x faster on multi-core CPUs).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.sim.optical_flow import compute_dense_optical_flow


def _process_episode(args_tuple: Tuple[str, int, int, bool, int]) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    npz_path_str, cursor, C_ev, include_flow, flow_stride = args_tuple
    d = np.load(npz_path_str)
    T = int(d["action"].shape[0])
    rgbs = d["rgb"]
    vox = d["event_voxel"]
    if vox.shape[-1] == 256 and vox.shape[-2] == 256:
        vox = vox.reshape(T, C_ev, 128, 2, 128, 2).max(axis=(3, 5))
    vox16 = vox.astype(np.float16)
    state = d["ee_state"].astype(np.float32)
    action = d["action"].astype(np.float32)
    vel = d["target_vel"].astype(np.float32)
    flows = None
    if include_flow:
        flows = np.empty((T, 2, 128, 128), dtype=np.float16)
        for t in range(T):
            prev_i = max(0, t - flow_stride)
            flows[t] = compute_dense_optical_flow(rgbs[prev_i], rgbs[t], out_size=128).astype(np.float16)
    return cursor, rgbs, vox16, state, action, vel, flows


def build_memmap(
    dataset_dir: Path,
    include_flow: bool = True,
    flow_stride: int = 2,
    num_workers: int = 8,
) -> None:
    meta = json.loads((dataset_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    episodes = meta["episodes"]
    total_steps = sum(int(ep["num_steps"]) for ep in episodes)
    mm_dir = dataset_dir / "memmap"
    mm_dir.mkdir(parents=True, exist_ok=True)

    d0 = np.load(dataset_dir / episodes[0]["file"])
    H, W, C_rgb = d0["rgb"].shape[1:]
    C_ev = d0["event_voxel"].shape[1]
    state_dim = d0["ee_state"].shape[1]
    action_dim = d0["action"].shape[1]

    rgb_mm = np.lib.format.open_memmap(
        mm_dir / "rgb.npy", mode="w+", dtype=np.uint8, shape=(total_steps, H, W, C_rgb)
    )
    ev_mm = np.lib.format.open_memmap(
        mm_dir / "event_voxel_128.npy", mode="w+", dtype=np.float16, shape=(total_steps, C_ev, 128, 128)
    )
    flow_mm = (
        np.lib.format.open_memmap(
            mm_dir / "optical_flow_128.npy", mode="w+", dtype=np.float16, shape=(total_steps, 2, 128, 128)
        )
        if include_flow
        else None
    )
    state_mm = np.lib.format.open_memmap(
        mm_dir / "ee_state.npy", mode="w+", dtype=np.float32, shape=(total_steps, state_dim)
    )
    action_mm = np.lib.format.open_memmap(
        mm_dir / "action.npy", mode="w+", dtype=np.float32, shape=(total_steps, action_dim)
    )
    vel_mm = np.lib.format.open_memmap(
        mm_dir / "target_vel.npy", mode="w+", dtype=np.float32, shape=(total_steps, 3)
    )

    ep_offsets = []
    tasks = []
    cursor = 0
    for ep in episodes:
        T = int(ep["num_steps"])
        tasks.append((str(dataset_dir / ep["file"]), cursor, C_ev, include_flow, flow_stride))
        ep_offsets.append(
            {
                "start": cursor,
                "length": T,
                "task": ep["prompt"],
                "tier": ep.get("tier", ""),
            }
        )
        cursor += T

    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        for cur, rgbs, vox16, state, action, vel, flows in tqdm(
            pool.map(_process_episode, tasks, chunksize=4),
            total=len(tasks),
            desc=f"Building memmap ({dataset_dir.name}, {num_workers}w)",
        ):
            T = action.shape[0]
            rgb_mm[cur : cur + T] = rgbs
            ev_mm[cur : cur + T] = vox16
            state_mm[cur : cur + T] = state
            action_mm[cur : cur + T] = action
            vel_mm[cur : cur + T] = vel
            if flow_mm is not None and flows is not None:
                flow_mm[cur : cur + T] = flows

    rgb_mm.flush()
    ev_mm.flush()
    state_mm.flush()
    action_mm.flush()
    vel_mm.flush()
    if flow_mm is not None:
        flow_mm.flush()

    index_meta = {
        "total_steps": total_steps,
        "num_episodes": len(episodes),
        "has_flow": include_flow,
        "episodes": ep_offsets,
    }
    (mm_dir / "memmap_index.json").write_text(json.dumps(index_meta, indent=2), encoding="utf-8")
    print(f"[Memmap] Built {total_steps} steps ({len(episodes)} eps) in {mm_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--no-flow", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    build_memmap(Path(args.dataset_dir), include_flow=not args.no_flow, num_workers=args.workers)


if __name__ == "__main__":
    main()
