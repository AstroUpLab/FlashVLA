<div align="center">

# FlashVLA: Wiener-Gated Asynchronous Event-VLA for High-Speed, Extreme Low-Light, and 3D Dynamic Manipulation

**Zizhe Wang**<sup>1,\*</sup>, **Yi Huang**<sup>2</sup>, **Jia Deng**<sup>1</sup>, **Jianing Li**<sup>3,&dagger;</sup>

<sup>1</sup>AstroUp Lab (向上跃升), Beijing, China &nbsp;|&nbsp;
<sup>2</sup>Harbin Institute of Technology, Beijing Research Institute &nbsp;|&nbsp;
<sup>3</sup>Peking University

<sup>\*</sup>Work done at AstroUp Lab (向上跃升). &nbsp; <sup>&dagger;</sup>Corresponding author: `lijianing@pku.edu.cn`

[![arXiv](https://img.shields.io/badge/arXiv-2612.14717-b31b1b.svg)](https://arxiv.org/abs/2612.14717)
[![PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](https://arxiv.org/pdf/2612.14717)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.2+-orange.svg)](https://mujoco.org/)

</div>

---

<p align="center">
  <img src="docs/figures/fig_arch_pipeline.png" width="98%" alt="FlashVLA-Wiener Architecture and Dual-Rate Asynchronous Pipeline"/>
</p>

## Overview

**FlashVLA** is an asynchronous neuromorphic Vision-Language-Action (Event-VLA) architecture designed for **high-speed (up to 0.70 m/s)**, **extreme low-light (0.04× illumination)**, **strobe-perturbed (6.25 Hz)**, and **3D gravity-accelerated** robotic manipulation.

### Core Contributions

1. **Scene-Threshold-Free Linear-Radiance Wiener Reliability Gate (`src/models/event_encoder.py`)**:
   Inverts sRGB gamma into linear irradiance ($I_{\mathrm{lin}} = I_{\mathrm{sRGB}}^{2.2}$) where CMOS readout noise is additive, combines the zero-DC Immerkaer high-pass noise estimator ($Q_{0.80} / 1.28155$) with noise-subtracted local structure variance to form a zero-privileged-label Wiener reliability prior $g_{\mathrm{Wiener}}^{\star} \in [0, 1]$, and anchors a pretrained VLM (SigLIP-B/16 or CLIP-ViT-B/16) onto a 50 Hz 5-bin event stream via **Event-Anchored Residual Fusion** ($\mathbf{F}_{\mathrm{ev}} + g_{\mathrm{rgb}} \odot \mathbf{F}_{\mathrm{rgb}}$).
2. **Disentangled Proprioceptive Causal-Confusion Elimination (`src/models/event_vla.py`)**:
   Isolates a severe proprioceptive shortcut in dynamic Flow-Matching VLAs: even with identical absolute actions, injecting proprioception into AdaLN alongside end-effector velocity achieves the lowest offline MSE (`0.0322`) while collapsing closed-loop grasp success by **-73.3 pts** (`97.3% → 24.0%`, velocity probe $R^2$: `0.774 → 0.456`). Eliminating it via time-only AdaLN, velocity removal, and 50% state dropout restores full closed-loop reactivity.
3. **10 Hz-VLM / 50 Hz-Event Asynchronous Control & 3-Line Action-Chunk Glide TG-CMR**:
   Caches the heavy VLM vision bundle every $K=5$ steps (**-80% VLM compute**, 15.6 ms latency) while running the 5-bin event encoder and 6-step Euler ODE expert at 50 Hz. Under full-contrast 6.25 Hz lighting strobes, 3-line **Action-Chunk Glide TG-CMR** detects global event floods ($f_{\max} > 0.20$) and smoothly glides along the buffered 480 ms action chunk, recovering **0.0% → 92.0%** strobe catching (**100.0%** dark-to-flash) zero-shot.
4. **Four-Track 500 Hz Physical MuJoCo Benchmark (`src/sim/`)**:
   Models linear-domain 32 ms shutter blur, CMOS readout noise, and a Prophesee EVK4 event sensor ($C_{\pm} \sim \mathcal{N}(0.20, 0.02^2)$, >120 dB HDR, 0.8 ms refractory period) across four dynamic manipulation tracks plus 6 cm stereo mounting parallax analysis.

<p align="center">
  <img src="docs/figures/fig0_teaser_tracks.png" width="98%" alt="Four-Track 500 Hz Physical Sensing Benchmark"/>
</p>

---

## Headline Results

### Track A: High-Speed & Extreme Low-Light Interception (1,200 eps, 3 Seeds `{42, 123, 2027}`)

| Method | Rate | T1 Med | T2 High | T3 Dark | **3-Tier Avg** | **0.60 m/s** | **0.70 m/s** | 0.04× Dark | $\|\text{err}\|_{0.04\times}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RGB-Only (25 Hz) | 25 Hz | 48.0±12.0 | 24.0±8.0 | 32.0±18.3 | 34.7±12.7 | 13.3±11.5 | 0.0±0.0 | 17.8±13.9 | 40.1±9.3 mm |
| E-VLA Adapter (25 Hz) | 25 Hz | 13.3±23.1 | 14.7±25.4 | 18.7±32.3 | 15.6±26.9 | 2.2±3.8 | 0.0±0.0 | 26.7±46.2 | 17.6±12.8 mm |
| PUMA RGB+Flow (25 Hz) | 25 Hz | 66.7±23.4 | 41.3±25.7 | 52.0±17.4 | 53.3±21.9 | 37.8±27.8 | 4.4±3.8 | 42.2±30.1 | 14.7±4.6 mm |
| Event-Only (50 Hz) | 50 Hz | 78.7±16.2 | 52.0±14.4 | 68.0±10.6 | 66.2±6.6 | 55.6±23.4 | 24.4±23.4 | 51.1±3.8 | 4.8±1.1 mm |
| No-Gate + FairAug (50 Hz) | 50 Hz | **97.3±2.3** | 80.0±12.0 | 89.3±10.1 | 88.9±5.4 | 84.4±13.9 | 66.7±6.7 | **80.0±6.7** | 5.8±1.5 mm |
| **FlashVLA-Wiener (Ours)** | **50 Hz** | **97.3±2.3** | **89.3±4.6** | **90.7±16.2** | **92.4±7.3** | **91.1±3.8** | **77.8±7.7** | 73.3±17.6 | **4.2±0.5 mm** |

<p align="center">
  <img src="docs/figures/fig1_trackA_curves.png" width="98%" alt="Track A Speed, Low-Light HDR, and 3-Seed Wiener Gate Curves"/>
</p>

### Tracks B, C, D & Cross-VLM Generalization (CLIP-ViT-B/16)

| Benchmark | PUMA (25 Hz) | Event-Only (50 Hz) | **FlashVLA-Wiener (Ours)** | Highlight |
| :--- | :---: | :---: | :---: | :--- |
| **Track B** (Motion-Semantic Identical Cubes) | 43.3% | 37.8% | **93.3%** (`Async-5: 87.8%`) | **100.0%** semantic accuracy, **+50.0 pts** vs. PUMA |
| **Track C** (Zero-Shot 6.25 Hz Strobe / Flash) | 0.0% / 76.0% | 0.0% / 4.0% | **92.0% / 100.0%** | 3-line Action-Chunk Glide TG-CMR (`76.0%` 3-proto avg) |
| **Track D** (3D Gravity 10° Ramp, 3 Seeds) | 10.4±4.5% | 43.0±11.2% | **66.7±9.9%** (`D3 Dark: 70.0%`) | **6.4×** PUMA under pure MuJoCo 3D gravity |
| **CLIP-ViT-B/16** (Zero-Retune Track A) | 62.7% (`0.0%` @ 0.70) | — | **93.3%** (`Async-5: 85.3%`) | Identical Wiener gate trajectory (`0.99 → 0.38`) |

---

## Installation

```bash
git clone git@github.com:AstroUpLab/FlashVLA.git
cd FlashVLA

conda create -n flashvla python=3.11 -y
conda activate flashvla
pip install -r requirements.txt
```

> **Note on Headless Rendering & Franka Assets**: Set `export MUJOCO_GL=egl` on headless Linux GPU servers. The simulator automatically locates `franka_emika_panda/panda.xml` from `mujoco-menagerie`, `robot_descriptions`, or `./assets/mujoco_menagerie/franka_emika_panda/panda.xml`.

---

## Quickstart & Reproduction

### 1. Verify Event Camera Physics & 500 Hz MuJoCo Environment
```bash
MUJOCO_GL=egl python scripts/test_event_sim.py
MUJOCO_GL=egl python scripts/verify_sim_and_events.py --episodes-per-tier 10
```

### 2. Collect 500 Hz Synchronized Datasets & Build Zero-RAM Memmap
```bash
# Track A (1,200 eps, 50 Hz high-speed & dark)
MUJOCO_GL=egl python src/data/collect_parallel.py \
  --config configs/sim_highspeed_50hz.yaml \
  --num-episodes 1200 --workers 8 \
  --out-dir data/trackA_50hz_1200

python src/data/build_memmap.py --dataset-dir data/trackA_50hz_1200 --with-flow

# Track B (800 eps, motion-semantic identical gray cubes)
MUJOCO_GL=egl python src/data/collect_parallel.py \
  --config configs/sim_trackB_motion_vla.yaml \
  --num-episodes 800 --workers 8 \
  --out-dir data/trackB_50hz_800
python src/data/build_memmap.py --dataset-dir data/trackB_50hz_800 --with-flow

# Track D (800 eps, 3D gravity-accelerated 10-deg ramp)
MUJOCO_GL=egl python src/data/collect_parallel.py \
  --config configs/sim_trackD_3d_ramp.yaml \
  --num-episodes 800 --workers 8 \
  --out-dir data/trackD_3d_ramp_800
python src/data/build_memmap.py --dataset-dir data/trackD_3d_ramp_800 --with-flow
```

### 3. Train & Evaluate FlashVLA-Wiener
```bash
# Train FlashVLA-Wiener (SigLIP-B/16, ~43 min on a single RTX 4090)
python scripts/train_vla.py \
  --dataset-dir data/trackA_50hz_1200 \
  --mode rgb_event_gated \
  --gate-calib wiener \
  --out-dir outputs/train_icml_trackA/flashvla_wiener \
  --epochs 20 --batch-size 64 --chunk-size 24 --flow-steps 6 --seed 42

# Closed-loop 50 Hz evaluation (Full & 10 Hz Async-5)
MUJOCO_GL=egl python src/eval/evaluate_closed_loop.py \
  --config configs/sim_highspeed_50hz.yaml \
  --ckpt outputs/train_icml_trackA/flashvla_wiener/best.pt \
  --episodes-per-tier 25 --episodes-per-speed 15 --episodes-per-light 15 \
  --replan-steps 1 --flow-samples 4 --flow-steps 6 --seed 2026 \
  --out-json outputs/eval_icml_trackA/flashvla_wiener.json

# Asynchronous Dual-Rate Inference (K=5 -> 10 Hz VLM + 50 Hz Event, -80% VLM compute)
MUJOCO_GL=egl python src/eval/evaluate_closed_loop.py \
  --config configs/sim_highspeed_50hz.yaml \
  --ckpt outputs/train_icml_trackA/flashvla_wiener/best.pt \
  --episodes-per-tier 25 --episodes-per-speed 15 --episodes-per-light 15 \
  --replan-steps 1 --vlm-cache-interval 5 --flow-samples 4 --flow-steps 6 --seed 2026 \
  --out-json outputs/eval_icml_trackA/flashvla_wiener_async5.json
```

### 4. Reproduce All Paper Suites
```bash
python scripts/run_icml_week1.py                 # Async Pareto, Frequency Disentanglement, Core Ablations
python scripts/run_icml_multiseed.py             # 3-Seed Statistical Suite (Tracks A & D)
python scripts/run_icml_tier2_rigor.py           # Disentangled Shortcut, Fair-Aug, Track B Wiener, RGB-Hist s=2
python scripts/run_icml_fairaug_multiseed.py     # 3-Seed No-Gate + FairAug Control
python scripts/run_icml_clip_backbone.py         # Cross-VLM Generalization (CLIP-ViT-B/16)
python scripts/eval_trackC_light_shock.py        # Track C Zero-Shot Lighting Shocks (Baselines)
python scripts/eval_trackC_tgcmr.py              # Track C Stale-Voxel vs. Action-Chunk Glide TG-CMR
python scripts/eval_icml_ood_and_failures.py     # OOD Speed/Shape Extrapolation & 60-Ep Failure Taxonomy
python scripts/eval_ood_tabletop.py --ckpt outputs/train_icml_trackA/flashvla_wiener/best.pt --out-json outputs/eval_icml_trackA/ood_tabletop_wiener.json
python scripts/make_icml_supp_video.py           # 720p Side-by-Side Comparison Video Generator
```

---

## Repository Structure

```text
FlashVLA/
├── configs/                         # 500 Hz MuJoCo configs for Tracks A, B, D & 6 cm stereo rig
├── src/
│   ├── sim/
│   │   ├── dynamic_grasp_env.py     # 500 Hz Franka FR3 MuJoCo env (planar, motion-sem, 3D gravity ramp)
│   │   ├── event_camera.py          # Physical shutter blur + Prophesee EVK4 5-bin voxel simulator
│   │   ├── optical_flow.py          # Dense Farneback optical flow (PUMA baseline)
│   │   └── intercept_expert.py      # Privileged dynamic interception expert for data collection
│   ├── models/
│   │   ├── event_encoder.py         # 5-Bin EventVoxelEncoder, Linear-Radiance Wiener Gate, Language-FiLM Binder
│   │   └── event_vla.py             # FlashVLA (SigLIP/CLIP + Event-Anchored Fusion + Flow-Matching Expert)
│   ├── data/                        # Parallel 500 Hz data collector & zero-RAM memmap builder
│   └── eval/
│       └── evaluate_closed_loop.py  # Closed-loop evaluator (Async VLM caching, temporal ensembling, homography)
├── scripts/                         # Training, ablations, multi-seed, Track C TG-CMR, CLIP, OOD & video scripts
├── docs/figures/                    # Architecture, teaser, and benchmark visualization assets
├── requirements.txt
└── LICENSE
```

---

## Citation

If you find FlashVLA useful in your research, please cite:

```bibtex
@article{wang2026flashvla,
  title={FlashVLA: Wiener-Gated Asynchronous Event-VLA for High-Speed, Extreme Low-Light, and 3D Dynamic Manipulation},
  author={Wang, Zizhe and Huang, Yi and Deng, Jia and Li, Jianing},
  journal={arXiv preprint arXiv:2612.14717},
  year={2026},
  url={https://arxiv.org/abs/2612.14717}
}
```
