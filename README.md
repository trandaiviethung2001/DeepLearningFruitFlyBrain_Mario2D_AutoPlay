# MaleCNS Connectome-Constrained Deep Reinforcement Learning for Super Mario Bros

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Verification](https://img.shields.io/badge/Tests-13%20Suites%20%7C%2046%20Unit%20Tests-brightgreen.svg)](run_all_tests.py)
[![World 1-1](https://img.shields.io/badge/World%201--1%20Greedy-100%25%20Flagpole%20(10%2F10)-success.svg)](#-empirical-results)
[![Sparsity](https://img.shields.io/badge/Sparsity-143.73%20(14%E2%80%9315%25%20Sparser)-purple.svg)](#-controlled-topological-ablation)

> **Embedding the authentic 30,000-neuron, 6,001,050-synapse adult fruit fly (*Drosophila melanogaster*) MaleCNS connectome as a frozen sparse recurrent reservoir inside a closed-loop Deep Reinforcement Learning (PPO) controller for *Super Mario Bros*.**

---

## Executive Overview

This repository investigates whether the physical, evolutionarily sculpted synaptic wiring diagram of an adult *Drosophila melanogaster* brain (Janelia Research Campus **MaleCNS**) can serve as an effective fixed recurrent inductive bias for closed-loop 60 FPS visuomotor control.

We extract an anatomical **30,000-neuron visuomotor subgraph** ($E = 6{,}001{,}050$ directed synapses, $99.33\%$ structural sparsity), freeze its connectivity matrix $W_{\mathrm{rec}}$ as an FP32-safe PyTorch sparse COO leaky-integrator core, route visual features strictly into **$9{,}201$ Visual Projection (VP)** neurons, decode premotor commands strictly from **$1{,}314$ Descending Neurons (DN)**, and train end-to-end with **Stabilized Sequence-Chunked Recurrent PPO**.

### Headline Results
- **$\sim\!770\times$ Critic Value Loss Reduction**: Online Welford return-variance reward normalization (without mean subtraction) reduces Critic Value Loss from `133.3` (`v2`) down to `0.148` (`v4`).
- **100% World 1-1 Mastery (`v4`)**: Achieves **10/10 flagpole wins** in Greedy evaluation ($X = 3{,}161.0 \pm 0.0$, Return $= 3{,}023.6 \pm 0.5$, $0\%$ death) and **$2{,}121.7 \pm 875.1$ mean $X$** (`30%` win, `100%` Goomba-1/Pipe-1/Pipe-2 clearance) in Stochastic mode — nearly **$4\times$ higher** than parameter-matched Dense GRU-1024 (`550.6`).
- **13.96%–15.17% Sparser Biological Population Coding**: Under matched $100\%$ World 1-1 mastery and $0.42\%$ trainable parameter parity (`6.44M` vs `6.42M`), authentic MaleCNS achieves $\ell_1/\ell_2 = 143.73$ (`94.91%` firing, Hoyer `0.170`) vs. degree-matched rewired null (`163.79`, `99.95%` firing) and Erdős–Rényi random sparse null (`165.53`, `100.0%` firing).
- **32-Stage Generalization (`v4` vs. `v5`)**: Single-stage `v4` achieves **zero-shot clearance of unseen World 3-2 ($X = 3{,}337$)**. Multi-stage 8-level curriculum fine-tuning (`v5`, `+130k` steps) preserves `100%` World 1-1 mastery while boosting unseen **Underwater transfer by `+134%`** (`396.7 → 927.0`, World 2-2 peak `1,755`).

---

## System Architecture

```text
[NES Video Frame] (240x256 RGB @ 60 FPS)
       │
       ▼  Luminance Grayscale → 84x84 Bilinear → 4-Frame Stack (frame_skip=4)
[Observation Tensor] (4, 84, 84) float32
       │
       ▼  Nature CNN Encoder: Conv(8x8,32) → Conv(4x4,64) → Conv(3x3,64) → FC(512)
[Visual Latent z_vis] R^512  (1,684,128 params)
       │
       ▼  Anatomical Sensory Adapter Linear(512 → 9,201)  (4,720,113 params)
[Visual Projection Neurons (VP)]  N_VP = 9,201
       │
       ▼  Leaky-Integrator Sparse COO Message Passing (FP32 spmm, k_ticks = 2)
╔═══════════════════════════════════════════════════════════════════════════╗
║       Frozen Drosophila MaleCNS Connectome Core (N = 30,000 Neurons)      ║
║       E = 6,001,050 Frozen Directed Synapses (99.33% Sparse, Row-Norm)    ║
║       h^(tau) = (1 - 0.5) * h^(tau-1) + 0.5 * tanh(W_rec h + u_in + b)    ║
║       Trainable: 30,000 intrinsic excitability biases b                   ║
║       Graph BFS Proof: 100% (1,314/1,314) DN reachable in <= 2 hops       ║
╚═══════════════════════════════════════════════════════════════════════════╝
       │
       ▼  Premotor Readout Slice
[Descending Neurons (DN)]  N_DN = 1,314
       │
       ├──────────────────────────────────────┐
       ▼                                      ▼
[Actor Head pi(a|s)]                   [Critic Head V(s)]
5 Discrete Actions (clipped [-20,20])  Scalar State Value
       │
       ▼  NES Hardware Auto-Unlatching (monitors RAM 0x001D ground contact)
[Mario2DEnv / MultiStageMarioEnv] (Worlds 1-1 .. 8-4, Welford Return-Std Norm)
```

### Parameter Parity
| Module | `ConnectomeMarioPolicy` (Model A) | `BaselineMarioPolicy` GRU-1024 (Model D) |
| :--- | :---: | :---: |
| Nature CNN (4-frame stack) | `1,684,128` | `1,684,128` |
| Sensory Adapter (`512 → 9,201 VP`) | `4,720,113` | — |
| Recurrent Core (`b` only / `GRUCell`) | `30,000` *(+ `6,001,050` frozen)* | `4,724,736` |
| Actor + Critic Readout Heads | `7,890` | `6,150` |
| **Total Trainable Parameters** | **`6,442,131`** | **`6,415,014`** (`0.42%` diff) |

---

## Core Engineering Features

1. **Welford Return-Variance Reward Normalization (`src/ppo_trainer.py`)**: Scales dense dopamine-shaped rewards by the running standard deviation of discounted returns (`clip ±10`) **without mean subtraction**, preserving optimal policies in variable-horizon episodes and persisting normalizer moments inside checkpoints.
2. **Sequence-Chunked Truncated BPTT (`L = 16`)**: Enables stable recurrent PPO across `30,000` hidden units within 8 GB GPU VRAM (RTX 2070, AMP FP16 with FP32-safe sparse `spmm`), zero-masking hidden states strictly at episode boundaries and separating true termination from time/stall truncation in GAE.
3. **Anti-LR-Freeze Guardrail & Scoped Resumption (`--min-lr 1e-5`)**: Prevents linear LR decay from stalling resumed runs at `1e-7`, auto-resets frozen checkpoint LRs on `--resume`, and scopes auto-resume strictly to the target `--checkpoint-out`.
4. **NES Hardware Button-A Auto-Unlatching (`src/environment.py`)**: Monitors NES RAM byte `0x001D` (`ground == 0`) to release button A for 1/60s upon landing, resolving NES hardware jump latching without altering the 5-action space.
5. **Multi-Stage Curriculum (`MultiStageMarioEnv`)**: Lazily caches per-stage emulators and distributes parallel workers across stage subsets (`--stages 1-1,1-2,2-1,...`) with distinct worker offsets (`i % len(stages)`) and zero ROM-reloading overhead.
6. **Zero-Dependency Live Training Monitor (`scripts/live_training_monitor.py`)**: Local HTTP + HTML5 Canvas dashboard polling metrics CSV every 2s (`--live-plot`) with automatic Critic-spike and LR-freeze warnings.

---

## Empirical Results

### Progressive World 1-1 Evaluation (10 Shared Seeds: `1000–1009`)
| Agent / Configuration | Mode | Steps | Mean Return | Mean Max $X$ | G1 / P1 / P2 | Flagpole Win |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Policy (`skip=4`) | Rand | — | `465.4 ± 182` | `566.3 ± 209` | `70 / 50 / 20%` | `0%` |
| BC Connectome (`72.63%` test acc) | Sample | `18.2k` | `535.2 ± 162` | `627.9 ± 178` | `100 / 60 / 30%` | `0%` |
| BC GRU-1024 (`74.69%` test acc) | Sample | `18.2k` | `350.8 ± 141` | `429.8 ± 155` | `50 / 30 / 10%` | `0%` |
| Connectome PPO `v2` (Unnormalized) | Sample | `1.06M` | `694.0 ± 370` | `783.6 ± 391` | `70 / 70 / 70%` | `0%` |
| Connectome PPO `v3` (+Welford Norm) | Sample | `493k` | `724.8 ± 418` | `810.3 ± 435` | `70 / 70 / 70%` | `0%` |
| **Connectome PPO `v4` (+Auto-Unlatch)** | **Sample** | **`251k`** | **`2,002.1 ± 852`** | **`2,121.7 ± 875`** | **`100 / 100 / 100%`** | **`30%`** |
| **Connectome PPO `v4` (+Auto-Unlatch)** | **Greedy** | **`251k`** | **`3,023.6 ± 0.5`** | **`3,161.0 ± 0.0`** | **`100 / 100 / 100%`** | **`100%`** |
| Dense Baseline GRU-1024 `v3` | Sample | `500k` | `461.0 ± 211` | `550.6 ± 238` | `50 / 40 / 20%` | `0%` |
| Dense Baseline GRU-1024 `v3` | Greedy | `500k` | `3,050.6 ± 0.0` | `3,161.0 ± 0.0` | `100 / 100 / 100%` | `100%` |

### Controlled Topological Ablation (10 Seeds / Model)
| Model Topology | Win Rate | Max $X$ | $\ell_1/\ell_2$ Sparsity *(Lower = Sparser)* | Normalized Hoyer | Firing Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A: Authentic MaleCNS (Bio.)** | **100%** | **`3,161 ± 0`** | **`143.73` (Best)** | **`0.170`** | **`94.91%`** |
| B: Degree-Matched Rewired (`12M` swaps) | 100% | `3,161 ± 0` | `163.79` (`+13.96%` denser) | `0.055` | `99.95%` |
| C: Erdős–Rényi Random Sparse ($N, E$) | 100% | `3,161 ± 0` | `165.53` (`+15.17%` denser) | `0.045` | `100.00%` |
| D: Dense GRU-1024 ($N=1\text{k}$) | 100% | `3,161 ± 0` | `30.62` *(scale $\sqrt{1024}=32$)* | `0.045` | `95.01%` |

### 32-Stage Generalization Benchmark (`v4` Single-Stage vs. `v5` 8-Stage Curriculum)
| Biome (Stages) | `v4` Greedy $X$ | `v4` Sample $X$ | `v5` Greedy $X$ | `v5` Sample $X$ | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Overworld (13) | **779.8** | **835.0** | 754.0 | 599.0 | `v4` clears unseen **World 3-2 (`3,337`)** |
| Underground (2) | 561.0 | **494.2** | **566.0** | 426.6 | Stable subterranean transfer |
| Athletics (7) | 326.6 | **467.0** | **390.6** | 401.8 | `v5` boosts Athletics Greedy (`+20%`) |
| Underwater (2) | 298.0 | 396.7 | 298.0 | **927.0** | **`v5` boosts unseen Underwater `+134%`** |
| Castle (8) | **324.6** | **356.2** | 242.8 | 279.5 | Puzzle-loop castles remain challenging |
| **Overall (32)** | **523.1** | **586.1** | 506.4 | 485.7 | `v5` preserves `100%` World 1-1 Greedy |

---

## Quickstart & Maintenance Guide

### 1. Environment Setup
```bash
# Clone & create virtual environment
python -m venv .venv

# Activate (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
# Activate (Linux / macOS)
# source .venv/bin/activate

# Install pinned dependencies (NumPy 1.x for gym-super-mario-bros / nes-py)
pip install -r requirements.txt
```

### 2. Run Verification & Unit Tests
```bash
# Fast pytest suite (PPO normalizer, multi-stage env, checkpointing, semantics)
pytest tests/test_ppo_trainer.py tests/test_env_semantics.py -v

# Full 13-suite end-to-end verification
python run_all_tests.py
```

### 3. Train Connectome PPO

#### Single-Stage World 1-1 Training (`v4` Recipe)
```bash
python -m src.ppo_trainer \
  --model-type connectome \
  --num-envs 4 \
  --rollout-steps 1024 \
  --batch-size 64 \
  --seq-len 16 \
  --lr 5e-5 \
  --min-lr 1e-5 \
  --ent-coef 0.003 \
  --auto-unlatch \
  --total-timesteps 250880 \
  --checkpoint-out checkpoints/connectome_ppo_v4.pt \
  --log-csv logs/connectome_ppo_v4_metrics.csv \
  --live-plot
```

#### Multi-Stage 8-Level Curriculum Fine-Tuning (`v5` Recipe)
```bash
python -m src.ppo_trainer \
  --model-type connectome \
  --stages 1-1,1-2,2-1,3-1,3-2,4-1,5-1,6-2 \
  --checkpoint-in checkpoints/connectome_ppo_v4.pt \
  --num-envs 4 \
  --rollout-steps 1024 \
  --batch-size 64 \
  --seq-len 16 \
  --lr 5e-5 \
  --min-lr 1e-5 \
  --ent-coef 0.008 \
  --auto-unlatch \
  --total-timesteps 130048 \
  --checkpoint-out checkpoints/connectome_ppo_v5.pt \
  --log-csv logs/connectome_ppo_v5_metrics.csv \
  --live-plot
```

> **Google Colab GPU Training:** Open [`train_colab.ipynb`](train_colab.ipynb) for a turnkey T4 GPU notebook with NumPy 2.x compatibility shims and automatic Google Drive checkpoint persistence.

### 4. Watch Agents Play & Run Benchmarks
```bash
# Watch trained Connectome v4 on World 1-1 (auto-reads auto_unlatch & frame_skip from checkpoint)
python play.py --model connectome --checkpoint checkpoints/connectome_ppo_v4.pt

# Watch Multi-Stage v5 on any stage (e.g., World 2-2 or 3-2) in stochastic mode
python play.py --model connectome --checkpoint checkpoints/connectome_ppo_v5.pt --stage 3-2 --sample

# Benchmark a checkpoint across all 32 stages (1 Greedy + 3 Sample episodes/stage)
python scripts/benchmark_all_stages.py \
  --ckpt checkpoints/connectome_ppo_v4.pt \
  --out logs/benchmark_v4_all_32_stages.json

# Launch standalone Live Training Monitor for any metrics CSV
python scripts/live_training_monitor.py --csv logs/connectome_ppo_v4_metrics.csv --port 8765
```

---

## Repository Structure

```text
DeepLearningFruitFlyBrain_/
├── src/                               # Core architecture, environment & PPO engine
│   ├── connectome_model.py            # ConnectomeMarioPolicy + FP32 sparse COO core
│   ├── baseline_model.py              # Parameter-matched Dense GRU-1024 baseline
│   ├── environment.py                 # Mario2DEnv, NES auto-unlatch & MultiStageMarioEnv
│   ├── ppo_trainer.py                 # Sequence-chunked PPO, Welford norm, anti-LR-freeze
│   ├── evaluation.py                  # Shared 10-seed Greedy/Sample evaluation protocol
│   ├── graph_baselines.py             # Maslov-Sneppen rewired & Erdős-Rényi null graphs
│   ├── bc_trainer.py                  # Episode-split Behavioral Cloning baseline
│   └── visualization.py               # Hoyer/l1-l2 sparsity & telemetry utilities
├── scripts/                           # Operational CLI tools
│   ├── play.py                        # Interactive 60 FPS NES player (--stage, --sample)
│   ├── benchmark_all_stages.py        # Automated 32-stage (128-episode) benchmark runner
│   ├── live_training_monitor.py       # Zero-dependency HTML5 Canvas live metrics server
│   ├── run_scientific_ablation.py     # Controlled topological ablation runner
│   └── build_fruitfly_simulation_dashboard.py # WebGL dashboard builder
├── tests/                             # Unit & integration regression suite (46+ tests)
├── dashboards/                        # Standalone interactive HTML/WebGL dashboards
├── logs/                              # Structured CSV/JSON training & benchmark logs
├── train_colab.ipynb                  # Ready-to-run Google Colab T4 training notebook
├── play.py                            # Root launcher shortcut -> scripts/play.py
├── run_all_tests.py                   # Unified 13-suite verification runner
├── requirements.txt                   # Pinned Python dependencies
└── .gitignore                         # Excludes checkpoints/, data/processed/, reports/
```

> **Note on Ignored Artifacts:** Large binary checkpoints (`checkpoints/*.pt`), raw/processed MaleCNS graph tensors (`data/processed/`), and academic report/slide deliverables (`reports/`, `*.pptx`, `logs/*.png`) are intentionally gitignored to keep version control lightweight and easy to maintain.

---

## Citation & License

```bibtex
@inproceedings{hung2026connectome_rl,
  title     = {Connectome-Constrained Deep Reinforcement Learning: Evaluating the Drosophila MaleCNS Wiring Diagram for Closed-Loop Visuomotor Control in Super Mario Bros},
  author    = {Tran Dai Viet Hung},
  booktitle = {Department of Computer Science and Engineering Final Research Project},
  year      = {2026}
}
```

Licensed under the **MIT License**. MaleCNS connectome data is provided by HHMI Janelia Research Campus under Janelia Open Science terms; *Super Mario Bros* is a trademark of Nintendo Co., Ltd.
