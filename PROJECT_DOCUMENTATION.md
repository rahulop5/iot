# UAV-Assisted IoT Network Simulation — Project Documentation

## 📋 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Research Paper Summary](#2-research-paper-summary)
3. [System Architecture](#3-system-architecture)
4. [Module-by-Module Code Walkthrough](#4-module-by-module-code-walkthrough)
5. [Algorithm Descriptions](#5-algorithm-descriptions)
6. [Novel Contribution: Q-Learning UAV Optimizer](#6-novel-contribution-q-learning-uav-optimizer)
7. [Results & Interpretation](#7-results--interpretation)
8. [How to Run](#8-how-to-run)
9. [Dependencies](#9-dependencies)
10. [File Structure](#10-file-structure)
11. [Group Members](#11-group-members)

---

## 1. Project Overview

### 1.1 Objective

This project replicates and extends the foundational research paper:

> **"Mobile Unmanned Aerial Vehicles (UAVs) for Energy-Efficient Internet of Things Communications"**
> by M. Mozaffari, W. Saad, M. Bennis, and M. Debbah
> *IEEE Transactions on Wireless Communications*, Vol. 16, No. 11, pp. 7574-7589, November 2017.

The paper addresses the problem of **minimizing total uplink transmit power** of ground IoT devices by jointly optimizing:
- **UAV 3D placement** — Where to position aerial base stations
- **Device-to-UAV association** — Which UAV each device connects to
- **Uplink power control** — How much power each device transmits

### 1.2 Our Extension (Novelty)

We extend the static UAV placement approach with a **Q-Learning-based adaptive UAV trajectory optimization** framework. This reinforcement learning layer enables UAVs to dynamically reposition themselves, learning from experience to find positions that minimize total system power consumption.

**Key Achievement:** The RL-optimized framework achieves **~50.7% reduction** in total transmit power compared to the static baseline.

---

## 2. Research Paper Summary

### 2.1 Problem Statement

In large-scale IoT networks, thousands of battery-constrained sensor nodes need to transmit data to base stations. Traditional terrestrial infrastructure may not provide adequate coverage. UAVs offer a flexible alternative with favorable line-of-sight (LoS) characteristics, but their positions must be carefully optimized.

### 2.2 Key Contributions of the Original Paper

1. **Optimal UAV Deployment:** Derives the optimal 3D positions for multiple UAVs to minimize IoT transmit power
2. **Device Association:** Formulates device-to-UAV mapping as a minimum-power assignment
3. **Power Control:** Implements SINR-constrained iterative power allocation
4. **Mobility Framework:** Proposes optimal UAV trajectory updates over time
5. **Performance Gains:** Demonstrates 45% power reduction over static aerial BSs

### 2.3 Mathematical Foundation

The core optimization problem is:

```
minimize    Σ p_i        (total transmit power)
subject to  SINR_i ≥ γ_min    ∀i    (QoS constraint)
            0 ≤ p_i ≤ P_max   ∀i    (power constraint)
```

where:
- `p_i` = transmit power of device `i`
- `SINR_i = (p_i · g_{i,j}) / (Σ_{k≠i,same channel} p_k · g_{k,j} + σ²)`
- `g_{i,j}` = channel gain between device `i` and UAV `j`
- `γ_min` = minimum SINR threshold (5 dB)
- `P_max` = maximum transmit power (0.2 W)

---

## 3. System Architecture

### 3.1 High-Level Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────┐
│                     iot_uav_sim.py (Main Orchestrator)           │
│                                                                  │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────────┐  │
│  │   PHASE 1   │  │   PHASE 2    │  │       PHASE 3          │  │
│  │  Network    │→ │  K-Means     │→ │  Iterative Power       │  │
│  │  Init       │  │  Clustering  │  │  Control (Baseline)    │  │
│  └─────────────┘  └──────────────┘  └────────────────────────┘  │
│         ↓                                      ↓                 │
│  ┌─────────────────────────┐  ┌──────────────────────────────┐  │
│  │       PHASE 4           │  │         PHASE 5              │  │
│  │  Q-Learning UAV         │→ │  Comparative Visualization   │  │
│  │  Optimization (Novel)   │  │  & Figure Export (8 figs)    │  │
│  └─────────────────────────┘  └──────────────────────────────┘  │
│         ↑                              ↑                         │
│  ┌──────┴──────┐  ┌──────────────┐  ┌──┴───────────────┐       │
│  │  uav_rl_    │  │  channel_    │  │  network_        │       │
│  │  optimizer  │  │  models.py   │  │  metrics.py      │       │
│  │  .py        │  │              │  │                   │       │
│  └─────────────┘  └──────────────┘  └───────────────────┘       │
└──────────────────────────────────────────────────────────────────┘
```

### 3.2 Data Flow

1. **Input:** Random spatial distribution of 100 IoT devices in 1000×1000m grid
2. **Channel Allocation:** K-Means clusters devices → assigns orthogonal channels
3. **Channel Gain Computation:** Air-to-Ground path loss + Rician fading → gain matrix G[N×M]
4. **Power Control:** Iterative SINR-constrained power allocation → baseline powers
5. **RL Optimization:** Q-Learning repositions UAVs → new positions → re-run power control
6. **Output:** 8 publication-quality figures + performance comparison metrics

---

## 4. Module-by-Module Code Walkthrough

### 4.1 `channel_models.py` — Wireless Channel Propagation Framework

**Purpose:** Implements realistic air-to-ground wireless channel models for UAV-IoT communications.

**Key Components:**

| Function | Description | Mathematical Basis |
|----------|-------------|-------------------|
| `compute_3d_distance()` | 3D Euclidean distance between device and UAV | `d = √(r² + H²)` |
| `compute_elevation_angle()` | Elevation angle from device to UAV | `θ = arctan(H/r)` |
| `free_space_path_loss()` | Free-space path loss in dB | `FSPL = 20log₁₀(d) + 20log₁₀(f) + C` |
| `los_probability()` | Probabilistic LoS model (Al-Hourani) | `P_LoS = 1/(1 + α·exp(-β(θ-α)))` |
| `composite_path_loss_db()` | Weighted LoS + NLoS path loss | `PL = P_LoS·(FSPL+η_LoS) + P_NLoS·(FSPL+η_NLoS)` |
| `rician_fading_gain()` | Rician fading for LoS links | `\|h\|² ~ non-central χ²` |
| `rayleigh_fading_gain()` | Rayleigh fading for NLoS links | `\|h\|² ~ Exponential(1)` |
| `compute_channel_gain()` | Complete channel gain (path loss + fading) | `g = \|h\|² / PL_linear` |
| `compute_channel_gain_matrix()` | Full N×M gain matrix | `G[i,j] for all device-UAV pairs` |
| `compute_sinr()` | Per-device SINR computation | `SINR = p·g / (I + σ²)` |
| `compute_all_sinr()` | System-wide SINR vector | Iterates over all N devices |

**Environment Parameters (Urban):**
- Carrier frequency: 2 GHz
- LoS parameters: α=9.61, β=0.16
- LoS excess loss: η_LoS = 1 dB
- NLoS excess loss: η_NLoS = 20 dB
- Rician K-factor: 15

### 4.2 `network_metrics.py` — Performance Evaluation Framework

**Purpose:** Computes comprehensive network performance metrics.

**Metrics Implemented:**

| Category | Metric | Formula |
|----------|--------|---------|
| **Power** | Total Transmit Power | `P_total = Σ p_i` |
| **Power** | Average Power | `P_avg = P_total / N` |
| **Power** | Power CDF | Sorted cumulative distribution |
| **Coverage** | Coverage Probability | `P_cov = (1/N)·Σ 1{SINR_i ≥ γ}` |
| **Coverage** | Outage Probability | `P_out = 1 - P_cov` |
| **Coverage** | Per-UAV Coverage | Coverage within each UAV cluster |
| **SINR** | Average/Median SINR | Statistics in dB |
| **SINR** | 5th/95th Percentile | Tail distribution analysis |
| **Fairness** | Jain's Fairness Index | `J = (Σx_i)² / (N·Σx_i²)` |
| **Efficiency** | Spectral Efficiency | `SE = log₂(1 + SINR)` bps/Hz |
| **Efficiency** | Energy Efficiency | `EE = ΣR_i / ΣP_i` bits/Joule |

### 4.3 `uav_rl_optimizer.py` — Q-Learning UAV Trajectory Optimizer

**Purpose:** The novel contribution — a reinforcement learning module that learns optimal UAV positions.

**Class: `QLearningUAVOptimizer`**

**MDP Formulation:**

| Component | Design |
|-----------|--------|
| **State** | Tuple of discretized (grid_x, grid_y) for each UAV |
| **Action** | 9-directional: 8 compass + hover, per UAV |
| **Reward** | Negative total transmit power: `r = -Σp_i` |
| **Q-Table** | Dictionary: `(state, action) → Q-value` |

**Hyperparameters:**

| Parameter | Symbol | Value | Rationale |
|-----------|--------|-------|-----------|
| Grid Resolution | - | 20×20 | Balance granularity vs. state space size |
| Learning Rate | α | 0.15 | Moderate — not too aggressive |
| Discount Factor | γ | 0.90 | Value future rewards |
| Initial ε | ε₀ | 0.95 | Start with heavy exploration |
| Terminal ε | ε_min | 0.05 | Maintain some exploration |
| ε Decay | δ | 0.992 | Gradual transition to exploitation |
| Episodes | E | 300 | Sufficient for convergence |
| Steps/Episode | T | 25 | Enough to explore neighborhood |

**Key Methods:**

- `_position_to_grid()` / `_grid_to_position()`: Discretization bridge between continuous and grid coordinates
- `_encode_state()`: Creates hashable state tuple from UAV positions
- `_select_action()`: ε-greedy action selection per UAV
- `_apply_actions()`: Executes movements with boundary clamping
- `_compute_reward()`: Runs full power control to evaluate UAV positions
- `train()`: Main training loop over episodes/steps with Q-value updates

### 4.4 `iot_uav_sim.py` — Main Simulation Orchestrator

**Purpose:** The master script that orchestrates all 5 simulation phases.

**Phase 1 — Network Initialization:**
- Generates random device positions (uniform in 1000×1000m)
- Initializes UAV positions randomly
- Sets all simulation parameters

**Phase 2 — K-Means Channel Allocation:**
- Runs silhouette analysis to evaluate clustering quality
- Applies K-Means with K=4 channels
- Reports channel distribution and inter-cluster distances

**Phase 3 — Baseline Power Control:**
- Computes channel gain matrix using `channel_models`
- Runs iterative power control (Foschini-Miljanic style)
- Evaluates baseline performance using `network_metrics`

**Phase 4 — Q-Learning Optimization:**
- Initializes `QLearningUAVOptimizer`
- Trains for 300 episodes × 25 steps
- Extracts best UAV positions found during training
- Re-runs power control with optimized positions
- Computes and compares performance metrics

**Phase 5 — Visualization:**
- Generates 8 publication-quality figures (300 DPI PNG):
  1. Channel allocation spatial map
  2. Baseline network topology
  3. Power convergence comparison
  4. RL-optimized network topology (with trajectory arrows)
  5. Q-Learning training curves (reward + epsilon)
  6. Power CDF comparison
  7. SINR distribution histogram
  8. Performance comparison bar charts

### 4.5 `iot_interactive_sandbox.py` — Interactive Demo

**Purpose:** Live Matplotlib GUI for interactive UAV repositioning demonstration.

**Features:**
- Drag-and-drop UAV repositioning with real-time power recalculation
- Toggle between shared/orthogonal channel modes
- Visual feedback on power reduction from channel allocation
- 40 devices, 3 UAVs for responsive rendering

---

## 5. Algorithm Descriptions

### 5.1 K-Means Spatial Clustering (Channel Allocation)

```
Algorithm: K-Means Channel Assignment
───────────────────────────────────────
Input: Device positions D = {d₁, d₂, ..., d_N}, K channels
Output: Channel assignment C = {c₁, c₂, ..., c_N}

1. Initialize K cluster centroids randomly
2. REPEAT until convergence:
   a. ASSIGN each device to nearest centroid:
      c_i = argmin_k ||d_i - μ_k||²
   b. UPDATE centroids:
      μ_k = (1/|S_k|) · Σ_{i∈S_k} d_i
3. Channel assignment: c_i = cluster label of device i
```

**Rationale:** Spatially close devices get the same channel → when used with orthogonal channels, co-channel devices are far apart → reduced interference.

### 5.2 Iterative Power Control (Foschini-Miljanic)

```
Algorithm: SINR-Constrained Power Control
───────────────────────────────────────────
Input: Channel gains G, SINR threshold γ, noise σ², P_max
Output: Power vector p, association vector a

1. Initialize p_i = P_max ∀i
2. FOR iteration t = 1 to T:
   FOR each device i:
     FOR each UAV j:
       Compute interference: I_j = σ² · |same_channel_devices|
       Compute required power: p_req = γ · (I_j + σ²) / g_{i,j}
     END
     Associate with min-power UAV: j* = argmin_j p_req(j)
     Update: p_i = min(p_req(j*), P_max)
   END
   Check convergence: |P_total(t) - P_total(t-1)| < ε
3. RETURN p, a
```

### 5.3 Q-Learning UAV Trajectory Optimization

```
Algorithm: Q-Learning UAV Repositioning
──────────────────────────────────────────
Input: Devices, initial UAV positions, hyperparameters
Output: Optimized UAV positions

1. Initialize Q-table Q(s,a) = 0 for all state-action pairs
2. Set exploration rate ε = 0.95
3. FOR episode e = 1 to 300:
   a. Reset UAV positions (with random perturbation)
   b. FOR step t = 1 to 25:
      i.   Encode state s_t from UAV grid positions
      ii.  Select action a_t via ε-greedy:
           With prob ε: random action
           With prob 1-ε: argmax_a Q(s_t, a)
      iii. Apply action: move each UAV by one grid cell
      iv.  Compute reward: r_t = -(total transmit power)
      v.   Bellman update:
           Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]
      vi.  Track best positions found
   c. Decay ε: ε ← max(0.05, ε × 0.992)
4. RETURN positions with lowest total power discovered
```

---

## 6. Novel Contribution: Q-Learning UAV Optimizer

### 6.1 Motivation

The original paper by Mozaffari et al. optimizes UAV positions as a static optimization problem — given device locations, find the optimal UAV placement. However, in real IoT networks:
- Device activity is **bursty and time-varying** (Poisson traffic)
- Network topology **changes over time** as devices join/leave
- Static optimization must be **re-solved from scratch** each time

A reinforcement learning approach can **learn generalizable policies** that adapt to changing conditions without re-optimization.

### 6.2 Why Q-Learning?

| Approach | Pros | Cons |
|----------|------|------|
| **Static Optimization** | Optimal for fixed topology | Requires re-solving for changes |
| **Deep RL (DQN)** | Handles continuous states | Complex, needs GPU, overfitting |
| **Q-Learning** ✓ | Model-free, tabular, interpretable | State space must be discretized |

Q-Learning was chosen because:
- The state space (UAV grid positions) is naturally discrete
- Tabular Q-values are interpretable and debuggable
- No neural network training overhead
- Sufficient for the 20×20 grid resolution

### 6.3 Technical Design Decisions

1. **Grid Discretization (20×20):** Each cell is 50m × 50m. Finer grids give better solutions but exponentially larger state spaces.

2. **Joint Action Space:** All 5 UAVs select actions simultaneously. The joint action tuple has 9⁵ = 59,049 possible combinations per state, making exploration crucial.

3. **Reward = Negative Power:** We use `r = -Σp_i` directly. Alternatives considered:
   - Power reduction ratio: `r = (P_prev - P_curr) / P_prev` (unstable)
   - Coverage + power combo: `r = w₁·coverage - w₂·power` (needs weight tuning)
   - Pure negative power is simplest and directly aligned with the optimization objective.

4. **Episode Structure:** Each episode starts from perturbed initial positions (not the same starting point) to explore diverse starting configurations.

---

## 7. Results & Interpretation

### 7.1 Key Results Summary

| Metric | Baseline (Static) | RL-Optimized | Change |
|--------|-------------------|--------------|--------|
| Total Transmit Power | 10.371 W | 5.108 W | **-50.7%** |
| Avg Power / Device | 103.7 mW | 51.1 mW | **-50.7%** |
| Average SINR | -12.11 dB | -11.30 dB | **+0.81 dB** |
| Total Spectral Efficiency | 9.33 bps/Hz | 12.21 bps/Hz | **+30.9%** |
| Energy Efficiency | 9.0×10⁵ bits/J | 2.39×10⁶ bits/J | **+165.6%** |
| Q-Table Size | — | 7,499 entries | — |
| Training Time | — | ~30 seconds | — |

### 7.2 Figure Descriptions

| Figure | Content | Key Insight |
|--------|---------|-------------|
| Fig 1 | Channel allocation map | K-Means creates spatially separated channel groups |
| Fig 2 | Baseline association topology | Random UAV placement → long association links |
| Fig 3 | Power convergence curves | Both methods converge within 2 iterations |
| Fig 4 | RL-optimized topology | UAVs moved closer to device clusters (trajectory arrows) |
| Fig 5 | Q-Learning training curves | Reward improves; ε decays from 0.95 → 0.05 |
| Fig 6 | Power CDF comparison | RL shifts power distribution leftward (lower powers) |
| Fig 7 | SINR histogram | RL produces slightly higher SINR values |
| Fig 8 | Performance bar charts | Side-by-side comparison of key metrics |

### 7.3 Why Does RL Improve Performance?

The RL agent learns to reposition UAVs **closer to dense clusters of devices**. This reduces the average path loss distance, which means:
- Devices require **less transmit power** to achieve the same SINR
- The power reduction is most significant for **edge devices** far from randomly-placed UAVs
- The effect compounds: lower interference from reduced powers → further power reduction

---

## 8. How to Run

### 8.1 Main Simulation

```bash
cd /home/rahul/work/iot
source venv/bin/activate
python iot_uav_sim.py
```

This executes all 5 phases and generates 8 figures (`fig1_*.png` through `fig8_*.png`).

**Expected runtime:** ~30-40 seconds (mostly Q-Learning training)

### 8.2 Interactive Sandbox

```bash
python iot_interactive_sandbox.py
```

Opens a GUI window. Drag UAVs (red triangles) with the mouse. Toggle channel mode with the button.

### 8.3 Compile IEEE Paper

```bash
cd ieee_paper
pdflatex main.tex
bibtex main        # if using .bib file
pdflatex main.tex
pdflatex main.tex  # second pass for references
```

Or use Overleaf (recommended): Upload `main.tex` and compile.

---

## 9. Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| Python | 3.10+ | Runtime |
| NumPy | 1.24+ | Numerical computation |
| Matplotlib | 3.7+ | Visualization |
| scikit-learn | 1.3+ | K-Means clustering |
| SciPy | 1.11+ | Scientific functions |

Install all:
```bash
pip install numpy matplotlib scikit-learn scipy
```

---

## 10. File Structure

```
iot/
├── iot_uav_sim.py              # Main simulation (5 phases, 8 figures)
├── channel_models.py           # Air-to-Ground channel propagation
├── network_metrics.py          # Performance evaluation framework
├── uav_rl_optimizer.py         # Q-Learning UAV optimizer (NOVELTY)
├── iot_interactive_sandbox.py  # Interactive drag-and-drop demo
├── script.py                   # IoT energy analytics (supplementary)
├── temp.py                     # ML prediction demo (supplementary)
│
├── ieee_paper/
│   └── main.tex                # IEEE conference paper (LaTeX)
│
├── fig1_channel_allocation.png # K-Means channel assignment map
├── fig2_network_topology.png   # Baseline device-UAV association
├── fig3_power_convergence.png  # Power control convergence
├── fig4_rl_optimized_topology.png  # RL-optimized association
├── fig5_rl_training_curve.png  # Q-Learning reward & epsilon curves
├── fig6_power_cdf.png          # Transmit power CDF comparison
├── fig7_sinr_distribution.png  # SINR histogram comparison
├── fig8_performance_comparison.png # Bar chart performance summary
│
├── PROJECT_DOCUMENTATION.md    # This document
├── Mobile_Unmanned_...pdf      # Original research paper
└── venv/                       # Python virtual environment
```

---

## 11. Group Members

| Name | Contribution |
|------|-------------|
| Member 1 | System model implementation, channel models |
| Member 2 | K-Means clustering, power control algorithm |
| Member 3 | Q-Learning optimizer design & training |
| Member 4 | Visualization, metrics computation, IEEE paper |

> **Note:** Fill in actual group member names and specific contribution details before submission.

---

*Last updated: May 2026*
*Course: IoT — IIIT Sri City*
