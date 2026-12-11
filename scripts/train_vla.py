"""Train EventFlowVLA across controlled modality/fusion variants (B0/B1/B2/Ours-A/Ours-B).

Also runs a post-training frozen-feature Velocity Linear Probe (Ridge regression on
target object velocity [vx, vy]) to quantify dynamical representation quality.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.event_vla import VALID_MODES, EventFlowVLA, EventVLAConfig
from src.sim.optical_flow import compute_dense_optical_flow


class DynamicGraspChunkDataset(Dataset):
    """Random-access dataset supporting both zero-RAM-overhead memmap arrays (for 1,200+ 50 Hz eps)
    and legacy per-episode .npz files.
    """

    def __init__(
        self,
        dataset_dir: Path,
        episode_indices: List[int],
        chunk_size: int = 16,
        rgb_history_len: int = 1,
        rgb_history_stride: int = 1,
        load_rgb: bool = True,
        load_event: bool = True,
        load_flow: bool = False,
        flow_stride: int = 2,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.chunk_size = chunk_size
        self.rgb_history_len = rgb_history_len
        self.rgb_history_stride = max(1, int(rgb_history_stride))
        self.load_rgb = load_rgb
        self.load_event = load_event
        self.load_flow = load_flow
        self.flow_stride = flow_stride

        with open(dataset_dir / "dataset_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.stats = meta["stats"]
        self.episodes_meta = [meta["episodes"][i] for i in episode_indices]

        mm_index_path = dataset_dir / "memmap" / "memmap_index.json"
        self.use_memmap = mm_index_path.exists()
        self.episodes: List[Dict[str, Any]] = []
        self.index: List[Tuple[int, int]] = []

        if self.use_memmap:
            mm_dir = dataset_dir / "memmap"
            mm_meta = json.loads(mm_index_path.read_text(encoding="utf-8"))
            self._mm_rgb = np.load(mm_dir / "rgb.npy", mmap_mode="r") if load_rgb else None
            self._mm_ev = np.load(mm_dir / "event_voxel_128.npy", mmap_mode="r") if load_event else None
            self._mm_flow = (
                np.load(mm_dir / "optical_flow_128.npy", mmap_mode="r")
                if (load_flow and mm_meta.get("has_flow", False))
                else None
            )
            self._mm_state = np.load(mm_dir / "ee_state.npy", mmap_mode="r")
            self._mm_action = np.load(mm_dir / "action.npy", mmap_mode="r")
            self._mm_vel = np.load(mm_dir / "target_vel.npy", mmap_mode="r")

            for local_ep_idx, global_ep_idx in enumerate(episode_indices):
                ep_rec = mm_meta["episodes"][global_ep_idx]
                start = int(ep_rec["start"])
                length = int(ep_rec["length"])
                self.episodes.append(
                    {
                        "start": start,
                        "length": length,
                        "task": ep_rec["task"],
                    }
                )
                for t in range(length):
                    self.index.append((local_ep_idx, t))
        else:
            for local_ep_idx, ep_m in enumerate(self.episodes_meta):
                npz = np.load(dataset_dir / ep_m["file"])
                ep_dict: Dict[str, Any] = {
                    "ee_state": npz["ee_state"].astype(np.float32),
                    "action": npz["action"].astype(np.float32),
                    "target_vel": npz["target_vel"].astype(np.float32),
                    "task": ep_m["prompt"],
                }
                if load_rgb or load_flow:
                    rgbs = npz["rgb"]
                    if load_rgb:
                        ep_dict["rgb"] = rgbs
                    if load_flow:
                        T_f = rgbs.shape[0]
                        flows = np.zeros((T_f, 2, 128, 128), dtype=np.float16)
                        for tf in range(T_f):
                            prev_i = max(0, tf - flow_stride)
                            flows[tf] = compute_dense_optical_flow(rgbs[prev_i], rgbs[tf], out_size=128).astype(
                                np.float16
                            )
                        ep_dict["event_voxel"] = flows
                if load_event:
                    vox = npz["event_voxel"]
                    if vox.shape[-1] == 256 and vox.shape[-2] == 256:
                        T_v, C_v = vox.shape[0], vox.shape[1]
                        vox = vox.reshape(T_v, C_v, 128, 2, 128, 2).max(axis=(3, 5))
                    ep_dict["event_voxel"] = vox
                self.episodes.append(ep_dict)

                num_steps = ep_dict["action"].shape[0]
                for t in range(num_steps):
                    self.index.append((local_ep_idx, t))

    def get_t0_sample(self, local_ep_idx: int) -> Dict[str, Any]:
        """Fetch step t=0 of a validation episode (works for both memmap and in-RAM modes)."""
        ep = self.episodes[local_ep_idx]
        if self.use_memmap:
            s0 = ep["start"]
            out: Dict[str, Any] = {
                "ee_state": np.array(self._mm_state[s0], dtype=np.float32),
                "action": np.array(self._mm_action[s0], dtype=np.float32),
                "task": ep["task"],
            }
            if self.load_rgb and self._mm_rgb is not None:
                out["rgb"] = np.array(self._mm_rgb[s0], dtype=np.uint8)
            if self.load_flow and self._mm_flow is not None:
                out["event_voxel"] = np.array(self._mm_flow[s0], dtype=np.float32)
            elif self.load_event and self._mm_ev is not None:
                out["event_voxel"] = np.array(self._mm_ev[s0], dtype=np.float32)
            return out
        out = {
            "ee_state": ep["ee_state"][0],
            "action": ep["action"][0],
            "task": ep["task"],
        }
        if self.load_rgb:
            out["rgb"] = ep["rgb"][0]
        if self.load_event or self.load_flow:
            out["event_voxel"] = ep["event_voxel"][0].astype(np.float32)
        return out

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ep_i, t = self.index[idx]
        ep = self.episodes[ep_i]

        if self.use_memmap:
            start = ep["start"]
            T = ep["length"]
            chunk_idxs = [start + min(t + k, T - 1) for k in range(self.chunk_size)]
            action_chunk = torch.from_numpy(np.array(self._mm_action[chunk_idxs], dtype=np.float32))
            ee_state = torch.from_numpy(np.array(self._mm_state[start + t], dtype=np.float32))
            target_vel = torch.from_numpy(np.array(self._mm_vel[start + t, :2], dtype=np.float32))

            sample: Dict[str, Any] = {
                "ee_state": ee_state,
                "action_chunk": action_chunk,
                "target_vel": target_vel,
                "task": ep["task"],
            }
            if self.load_rgb and self._mm_rgb is not None:
                if self.rgb_history_len > 1:
                    hist_idxs = [
                        start + max(0, t - self.rgb_history_stride * (self.rgb_history_len - 1 - k))
                        for k in range(self.rgb_history_len)
                    ]
                    imgs = np.array(self._mm_rgb[hist_idxs], dtype=np.uint8)
                    sample["rgb"] = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
                else:
                    img = np.array(self._mm_rgb[start + t], dtype=np.uint8)
                    sample["rgb"] = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            if self.load_flow and self._mm_flow is not None:
                sample["event_voxel"] = torch.from_numpy(np.array(self._mm_flow[start + t], dtype=np.float32))
            elif self.load_event and self._mm_ev is not None:
                sample["event_voxel"] = torch.from_numpy(np.array(self._mm_ev[start + t], dtype=np.float32))
            return sample

        T = ep["action"].shape[0]
        chunk_idxs = [min(t + k, T - 1) for k in range(self.chunk_size)]
        action_chunk = torch.from_numpy(ep["action"][chunk_idxs])
        ee_state = torch.from_numpy(ep["ee_state"][t])
        target_vel = torch.from_numpy(ep["target_vel"][t, :2])

        sample = {
            "ee_state": ee_state,
            "action_chunk": action_chunk,
            "target_vel": target_vel,
            "task": ep["task"],
        }

        if self.load_rgb:
            if self.rgb_history_len > 1:
                hist_idxs = [
                    max(0, t - self.rgb_history_stride * (self.rgb_history_len - 1 - k))
                    for k in range(self.rgb_history_len)
                ]
                imgs = ep["rgb"][hist_idxs]
                sample["rgb"] = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
            else:
                img = ep["rgb"][t]
                sample["rgb"] = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        if self.load_event or self.load_flow:
            vox = ep["event_voxel"][t].astype(np.float32)
            sample["event_voxel"] = torch.from_numpy(vox)

        return sample


@torch.no_grad()
def run_velocity_linear_probe(
    model: EventFlowVLA,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    max_samples: int = 2000,
) -> Dict[str, float]:
    """Fit a linear probe on frozen conditioning features to predict target velocity (vx, vy)."""
    model.eval()

    def collect_feats(loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        total = 0
        for batch in loader:
            rgb = batch["rgb"].to(device) if "rgb" in batch else None
            ev = batch["event_voxel"].to(device) if "event_voxel" in batch else None
            state = batch["ee_state"].to(device)
            tasks = batch["task"]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                feat = model.extract_fused_features(rgb, ev, state, tasks)
            xs.append(feat.float().cpu().numpy())
            ys.append(batch["target_vel"].numpy())
            total += len(tasks)
            if total >= max_samples:
                break
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    X_tr, y_tr = collect_feats(train_loader)
    X_va, y_va = collect_feats(val_loader)

    reg = Ridge(alpha=1.0)
    reg.fit(X_tr, y_tr)
    pred = reg.predict(X_va)
    rmse = float(np.sqrt(np.mean((pred - y_va) ** 2)))
    r2 = float(reg.score(X_va, y_va))
    return {"vel_probe_rmse_mps": rmse, "vel_probe_r2": r2}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EventFlowVLA baseline/variant")
    parser.add_argument("--dataset-dir", type=str, default="data/dynamic_grasp_v1")
    parser.add_argument("--mode", type=str, default="rgb_event_expert", choices=list(VALID_MODES))
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--backbone", type=str, default="google/siglip-base-patch16-224")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--rgb-history-len", type=int, default=3)
    parser.add_argument("--rgb-history-stride", type=int, default=1)
    parser.add_argument("--init-ckpt", type=str, default=None)
    parser.add_argument(
        "--gate-calib",
        type=str,
        default="wiener",
        choices=["wiener", "fixed_wiener", "none", "lum_legacy"],
    )
    parser.add_argument("--no-asym-rgb-aug", action="store_true")
    parser.add_argument("--baseline-rgb-aug", action="store_true")
    parser.add_argument("--symmetric-gate", action="store_true")
    parser.add_argument("--collapse-event-bins", action="store_true")
    parser.add_argument("--causal-shortcut-ablation", action="store_true")
    parser.add_argument("--adaln-state-shortcut", action="store_true")
    parser.add_argument("--relative-actions-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir or f"outputs/train/{args.mode}")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(dataset_dir / "dataset_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    n_eps = meta["num_episodes"]
    perm = np.random.default_rng(args.seed).permutation(n_eps)
    n_val = max(1, int(round(0.1 * n_eps)))
    val_eps = perm[:n_val].tolist()
    train_eps = perm[n_val:].tolist()

    raw_state_mean = meta["stats"]["ee_state_mean"]
    raw_state_std = meta["stats"]["ee_state_std"]
    use_state_shortcut = bool(args.causal_shortcut_ablation or args.adaln_state_shortcut)
    use_rel_actions = bool(args.causal_shortcut_ablation or args.relative_actions_only)
    # Use 4-dim [ee_x, ee_y, ee_z, grip] (drop ee_vel) unless running proprioceptive shortcut ablation!
    if len(raw_state_mean) == 7 and not use_state_shortcut:
        s_mean = raw_state_mean[:3] + [raw_state_mean[6]]
        s_std = raw_state_std[:3] + [raw_state_std[6]]
    else:
        s_mean = raw_state_mean
        s_std = raw_state_std

    cfg = EventVLAConfig(
        mode=args.mode,
        backbone_name=args.backbone,
        state_dim=len(s_mean),
        chunk_size=args.chunk_size,
        flow_steps=args.flow_steps,
        rgb_history_len=args.rgb_history_len if args.mode == "rgb_history" else 1,
        rgb_history_stride=args.rgb_history_stride if args.mode == "rgb_history" else 1,
        use_relative_actions=use_rel_actions,
        state_dropout_prob=0.0 if use_state_shortcut else 0.50,
        state_noise_std=0.0 if use_state_shortcut else 0.025,
        gate_calib_mode=args.gate_calib,
        use_asymmetric_rgb_aug=not args.no_asym_rgb_aug,
        apply_rgb_aug_to_baselines=args.baseline_rgb_aug,
        event_anchored_fusion=not args.symmetric_gate,
        collapse_event_bins=args.collapse_event_bins,
        causal_shortcut_ablation=use_state_shortcut,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"[Train] Mode={cfg.mode} | Backbone={cfg.backbone_name} | TrainEps={len(train_eps)} ValEps={len(val_eps)} "
        f"| RelAct={cfg.use_relative_actions} | StateShortcut={cfg.causal_shortcut_ablation} "
        f"| BaseAug={cfg.apply_rgb_aug_to_baselines} | HistStride={cfg.rgb_history_stride}"
    )
    model = EventFlowVLA(cfg).to(device)
    if args.init_ckpt:
        init_sd = torch.load(args.init_ckpt, map_location=device, weights_only=False)["model_state_dict"]
        model.load_state_dict(init_sd, strict=True)
        print(f"[Train] Initialized weights from {args.init_ckpt}")
    if cfg.use_relative_actions and "rel_action_mean" in meta["stats"]:
        a_mean = meta["stats"]["rel_action_mean"]
        a_std = meta["stats"]["rel_action_std"]
    else:
        a_mean = meta["stats"]["action_mean"]
        a_std = meta["stats"]["action_std"]
    model.set_norm_stats(
        action_mean=a_mean,
        action_std=a_std,
        state_mean=s_mean,
        state_std=s_std,
    )

    train_ds = DynamicGraspChunkDataset(
        dataset_dir,
        train_eps,
        chunk_size=cfg.chunk_size,
        rgb_history_len=cfg.rgb_history_len,
        rgb_history_stride=cfg.rgb_history_stride,
        load_rgb=model.uses_rgb,
        load_event=model.uses_event,
        load_flow=model.uses_flow,
    )
    val_ds = DynamicGraspChunkDataset(
        dataset_dir,
        val_eps,
        chunk_size=cfg.chunk_size,
        rgb_history_len=cfg.rgb_history_len,
        rgb_history_stride=cfg.rgb_history_stride,
        load_rgb=model.uses_rgb,
        load_event=model.uses_event,
        load_flow=model.uses_flow,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    vision_params = []
    other_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("vision_model."):
            vision_params.append(p)
        else:
            other_params.append(p)
    trainable_params = vision_params + other_params
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"[Train] Parameters: {n_trainable/1e6:.2f}M trainable "
        f"(vision={sum(p.numel() for p in vision_params)/1e6:.2f}M @ {args.lr*0.1:.1e}, "
        f"head/event={sum(p.numel() for p in other_params)/1e6:.2f}M @ {args.lr:.1e}) / "
        f"{n_total/1e6:.2f}M total"
    )

    param_groups = []
    if vision_params:
        param_groups.append({"params": vision_params, "lr": args.lr * 0.1})
    if other_params:
        param_groups.append({"params": other_params, "lr": args.lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=1e-5)

    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_losses = []
        for batch in train_loader:
            rgb = batch["rgb"].to(device, non_blocking=True) if "rgb" in batch else None
            ev = batch["event_voxel"].to(device, non_blocking=True) if "event_voxel" in batch else None
            state = batch["ee_state"].to(device, non_blocking=True)
            chunk = batch["action_chunk"].to(device, non_blocking=True)
            tasks = batch["task"]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, _ = model.compute_loss(rgb, ev, state, tasks, chunk)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            tr_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        # Deterministic validation flow sampling removes random-tau noise when selecting best.pt
        val_rng_state = torch.random.get_rng_state()
        val_cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        torch.manual_seed(args.seed + 9999)
        with torch.no_grad():
            for batch in val_loader:
                rgb = batch["rgb"].to(device, non_blocking=True) if "rgb" in batch else None
                ev = batch["event_voxel"].to(device, non_blocking=True) if "event_voxel" in batch else None
                state = batch["ee_state"].to(device, non_blocking=True)
                chunk = batch["action_chunk"].to(device, non_blocking=True)
                tasks = batch["task"]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    v_loss, _ = model.compute_loss(rgb, ev, state, tasks, chunk)
                val_losses.append(float(v_loss.item()))
        torch.random.set_rng_state(val_rng_state)
        if val_cuda_state is not None:
            torch.cuda.set_rng_state(val_cuda_state, device)

        tr_mean = float(np.mean(tr_losses))
        va_mean = float(np.mean(val_losses))
        extra_msg = ""
        if epoch % 5 == 0 or epoch == args.epochs:
            # Pure visual/event grounding check at t=0 (arm at identical home pose -> zero state shortcut!)
            t0_errs = []
            for local_i in range(min(20, len(val_ds.episodes))):
                s0 = val_ds.get_t0_sample(local_i)
                rgb0 = (
                    torch.from_numpy(s0["rgb"]).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                    if model.uses_rgb and cfg.rgb_history_len == 1
                    else (
                        torch.from_numpy(np.stack([s0["rgb"]] * cfg.rgb_history_len, axis=0))
                        .permute(0, 3, 1, 2)
                        .unsqueeze(0)
                        .float()
                        .to(device)
                        / 255.0
                        if model.uses_rgb
                        else None
                    )
                )
                ev0 = (
                    torch.from_numpy(s0["event_voxel"]).unsqueeze(0).to(device)
                    if (model.uses_event or model.uses_flow)
                    else None
                )
                st0 = torch.from_numpy(s0["ee_state"]).unsqueeze(0).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pred0, _ = model.sample_action_chunk(rgb0, ev0, st0, [s0["task"]], num_samples=2)
                gt0 = s0["action"][:3]
                pr0 = pred0[0, 0, :3].float().cpu().numpy()
                t0_errs.append(float(np.linalg.norm(gt0 - pr0) * 1000.0))
            extra_msg = f" | val_t0_err={np.mean(t0_errs):.1f}mm"

        history.append({"epoch": epoch, "train_mse": tr_mean, "val_mse": va_mean})
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | train_flow_mse={tr_mean:.4f} | "
            f"val_flow_mse={va_mean:.4f}{extra_msg} | elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

        if va_mean < best_val_loss:
            best_val_loss = va_mean
            torch.save(
                {
                    "cfg": cfg.__dict__,
                    "model_state_dict": model.state_dict(),
                    "stats": meta["stats"],
                    "epoch": epoch,
                    "val_mse": va_mean,
                },
                out_dir / "best.pt",
            )

    torch.save(
        {
            "cfg": cfg.__dict__,
            "model_state_dict": model.state_dict(),
            "stats": meta["stats"],
            "epoch": args.epochs,
            "val_mse": va_mean,
        },
        out_dir / "last.pt",
    )

    # Load best checkpoint and run frozen Velocity Linear Probe diagnostic
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    probe_metrics = run_velocity_linear_probe(model, train_loader, val_loader, device)
    print(
        f"[Velocity Probe] Mode={cfg.mode} | RMSE={probe_metrics['vel_probe_rmse_mps']:.4f} m/s | "
        f"R2={probe_metrics['vel_probe_r2']:.4f}"
    )

    summary = {
        "cfg": cfg.__dict__,
        "best_val_mse": best_val_loss,
        "probe_metrics": probe_metrics,
        "history": history,
    }
    with open(out_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
