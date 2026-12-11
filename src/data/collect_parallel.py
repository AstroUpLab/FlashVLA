"""Fast multi-process parallel expert episode collector (6-8x faster than single-process)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel expert data collector")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--num-episodes", type=int, default=800)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--base-seed", type=int, default=5000)
    parser.add_argument("--extra-merge-inputs", nargs="*", default=[])
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    shards_root = out_dir.parent / f".shards_{out_dir.name}"
    shards_root.mkdir(parents=True, exist_ok=True)

    per_worker = [args.num_episodes // args.num_workers] * args.num_workers
    for i in range(args.num_episodes % args.num_workers):
        per_worker[i] += 1

    py = sys.executable
    procs: List[subprocess.Popen] = []
    shard_dirs: List[Path] = []
    t0 = time.time()

    print(
        f"[ParallelCollect] Launching {args.num_workers} workers for {args.num_episodes} episodes "
        f"(config={Path(args.config).name})...",
        flush=True,
    )
    for w_idx, n_ep in enumerate(per_worker):
        if n_ep <= 0:
            continue
        s_dir = shards_root / f"worker_{w_idx:02d}"
        shard_dirs.append(s_dir)
        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        cmd = [
            py,
            str(ROOT / "src" / "data" / "collect_dataset.py"),
            "--config",
            args.config,
            "--out-dir",
            str(s_dir),
            "--num-episodes",
            str(n_ep),
            "--seed",
            str(args.base_seed + w_idx * 10000),
        ]
        log_f = open(shards_root / f"worker_{w_idx:02d}.log", "w", encoding="utf-8")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT))

    failed = 0
    for idx, p in enumerate(procs):
        rc = p.wait()
        if rc != 0:
            failed += 1
            print(f"[ERROR] Worker {idx} exited with code {rc}!", flush=True)
    if failed > 0:
        raise RuntimeError(f"{failed} collection worker(s) failed; inspect logs in {shards_root}")

    print(f"[ParallelCollect] All workers finished in {time.time() - t0:.1f}s. Merging shards...", flush=True)
    merge_inputs = [str(Path(p).resolve()) for p in args.extra_merge_inputs] + [str(d) for d in shard_dirs]
    subprocess.run(
        [
            py,
            str(ROOT / "src" / "data" / "merge_datasets.py"),
            "--inputs",
            *merge_inputs,
            "--out-dir",
            str(out_dir),
        ],
        check=True,
    )
    print(f"[ParallelCollect] Unified dataset ready at {out_dir}", flush=True)


if __name__ == "__main__":
    main()
