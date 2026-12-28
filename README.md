# Sym-DP + TCMC: Symmetry-Regularized Differentiable Physics with Active-Yaw Clearance Memory for Quadrotor Obstacle Avoidance

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Deploy Params: 514,496](https://img.shields.io/badge/Deploy%20Params-514%2C496%20(0%20overhead)-148F77.svg)](#computational-efficiency)
[![CPU Rate: 1,795 Hz](https://img.shields.io/badge/CPU%20Control%20Rate-1%2C795%20Hz%20(0.56%20ms)-1B4F72.svg)](#computational-efficiency)

Official implementation, pretrained 3-seed weights, formal evaluation suite, and vector figure generation scripts for **Sym-DP + TCMC** — a zero-neural-parameter-overhead training–deployment framework that solves **lateral policy asymmetry** and **full-FOV symmetric deadlock** in differentiable-physics vision-based quadrotor flight across large-scale, occlusion-dominated obstacle environments.

<p align="center">
  <img src="paper_figures/Fig2_Method_Framework.png" width="96%" alt="Sym-DP + TCMC Framework">
</p>

---

## Key Highlights

- **Zero Neural Parameter Overhead**: Uses the **100% unmodified upstream 514,496-parameter CNN-GRU policy** (`model.py`) and **100% unmodified upstream CUDA differentiable physics simulator** (`env_cuda.py`) — no auxiliary decoders, no curriculum hacks, no out-of-distribution training leakage.
- **Stage I — Offline `Sym-DP` Fine-Tuning (`symdp/train.py`)**: Enforces exact $Z_2$ left–right mirror equivariance via a parallel flipped rollout branch ($\mathcal{L}_{\text{sym}}$) alongside explicit safety-prioritized control (`coef_v=0.6`, `coef_collide=13.5`) and rotation-invariant anti-stall progress (`coef_stall=1.0`, `coef_goal_prog=0.5`).
- **Stage II — Online `TCMC` Controller (`symdp/tcmc.py`)**: Lightweight, strictly $Z_2$-equivariant **Temporal Clearance Memory Commitment** with pre-occlusion lateral clearance memory ($m_t$), wide-obstacle $Q_{0.75}$ stall gating, and slew-limited active-yaw subgoal reference ($\le 120^\circ/\text{s}$) that exposes occluded obstacle corners into the camera FOV while keeping policy inputs strictly in-distribution.
- **Onboard Real-Time Ready**: Runs at **1,269 Hz on GPU (0.79 ms/step)** and **1,795 Hz on CPU (0.56 ms/step)** for `Batch=1`.

---

## Verified 3-Seed Results (21,600 Trajectories: 5 Scenes × 4/6/8 m/s × 480 Trials × 3 Seeds)

<p align="center">
  <img src="paper_figures/Fig4_Main_2x2_Performance.png" width="96%" alt="Main 3-Seed Performance">
</p>

### Table 1: 5-Scene Macro Average (Mean ± Sample Std across 3 Independent Training Seeds)

| Method | N | SR (%) ↑ | Crash (%) ↓ | TO (%) ↓ | Half-Space Gap (pp) ↓ | `v_succ` (m/s) | `T_goal` (s) | Detour ↓ | MinGap / P5 (m) ↑ | Jerk (m/s³) ↓ | Yaw P95 (°/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| Original DP (`0004`) | 1 | 61.81 | 6.15 | 32.04 | 34.11 | 3.98 | 5.03 | 1.16 | 0.28 / 0.08 | 8.1 | 28.4 |
| Original DP + TCMC | 1 | 92.01 | 7.50 | 0.49 | 3.92 | 3.97 | 6.25 | 1.50 | 0.31 / 0.07 | 8.5 | 138.2 |
| Sym-DP (ours, raw) | 3 | 68.67 ± 2.83 | **1.81 ± 0.17** | 29.52 ± 2.75 | 9.53 ± 8.08 | 3.75 ± 0.09 | 5.47 ± 0.33 | 1.16 ± 0.00 | 0.35 / 0.13 | **7.0 ± 0.4** | 27.9 ± 0.3 |
| **Sym-DP + TCMC (Ours)** | **3** | **96.93 ± 0.30** | **2.70 ± 0.28** | **0.38 ± 0.02** | **0.98 ± 0.23** | **3.74 ± 0.04** | **6.25 ± 0.13** | **1.40 ± 0.02** | **0.37 / 0.14** | **7.3 ± 0.3** | **134.0 ± 0.3** |

- **Per-Scene Success Rate (`Sym-DP + TCMC`)**: `Cluttered`: **90.62 ± 0.35%** | `Wide-Block`: **99.51 ± 0.21%** | `Full-FOV Wall`: **99.05 ± 0.49%** | `Staggered-Wide`: **98.31 ± 0.22%** (7.8× lower crash than `Original DP + TCMC`) | `Staggered-Tight`: **97.13 ± 0.97%** (3.9× lower crash).
- **Statistical Significance**: All **9/9 paired McNemar two-sided tests** across all 3 seeds yield **$p < 10^{-4}$**.
- **Stress-Test Robustness (Table 3)**: Under 0.10 m depth noise, 10% pixel dropout, and 2× wind, `Sym-DP + TCMC` maintains **95.76%–99.68%** SR on `Full-FOV Wall` and `Staggered-Tight` with **3.9×–4.7× lower crash** than `Original DP + TCMC`.

---

## Repository Structure

```text
Sym-DP/
├── env_cuda.py                     # Unmodified upstream CUDA differentiable physics simulator
├── model.py                        # Unmodified upstream 514,496-parameter CNN-GRU policy
├── src/                            # CUDA kernels (quadsim_cuda) & setup.py
├── symdp/
│   ├── train.py                    # Clean 2-phase Sym-DP fine-tuning (zero dead code)
│   └── tcmc.py                     # Standalone Z2-equivariant TCMC controller
├── evaluation/
│   ├── eval_sci_formal_suite.py    # Reproduces Tables 1–4, McNemar p-values, mirror probe & stress tests
│   └── scenes/                     # Wide-Block, Full-FOV Wall, Staggered-Wide, Staggered-Tight
├── scripts/
│   ├── train_3seeds.sh             # One-click 3-seed reproduction (seeds 20261028/29/30)
│   ├── eval_all_tables.sh          # One-click full evaluation + vector figure generation
│   ├── generate_paper_figures.py   # Generates Fig 1–6 (.pdf/.svg/.png @ 300 DPI)
│   └── plot_real_trajs_from_npz.py # Generates real rollout trajectories & TCMC time-series (Fig 7–8)
├── weights/                        # Pretrained Official DP (0004) + 3-seed Sym-DP deploy weights
├── results/sci_formal_3seeds/      # Official verified Table 1–4 Markdown & CSV outputs
├── paper_figures/                  # Publication-ready SCI vector figures
└── docs/                           # Paper blueprint & codebase redundancy audit
```

---

## Quick Start & Reproduction

### 1. Environment & CUDA Simulator Build
```bash
conda create -n symdp python=3.10 -y
conda activate symdp
pip install -r requirements.txt

# Build the differentiable physics CUDA extension
cd src && python setup.py install && cd ..
```

### 2. Evaluate Pretrained 3-Seed Weights (Reproduce All 4 Tables)
```bash
bash scripts/eval_all_tables.sh
```

### 3. Retrain All 3 Seeds From Scratch (Starting From Official `0004`)
```bash
# ~22 min per seed on RTX 4090 (~66 min total)
bash scripts/train_3seeds.sh
```

---

## Computational Efficiency

| Device | Model | Deploy Params | Latency (ms/step, Batch=1) | Max Control Rate (Hz) |
| :--- | :--- | ---: | ---: | ---: |
| CUDA (RTX 4090) | Original DP | 514,496 | 0.353 | 2,830.0 |
| CUDA (RTX 4090) | **Sym-DP + TCMC** | **514,496** | **0.788** | **1,268.7** |
| CPU | Original DP | 514,496 | 0.244 | 4,094.9 |
| CPU | **Sym-DP + TCMC** | **514,496** | **0.557** | **1,795.4** |

---

## Acknowledgements
Built upon the differentiable physics quadrotor simulator from *DiffPhysDrone* (Zhang et al., *Nature Machine Intelligence*, 2025).
