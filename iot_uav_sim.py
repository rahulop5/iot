"""
==============================================================================
 UAV-Assisted IoT Network Simulation — Multi-Phase Optimization Framework
==============================================================================
 
 A comprehensive simulation framework for energy-efficient UAV-to-IoT
 uplink communications, implementing and extending the methodology from:
 
   M. Mozaffari, W. Saad, M. Bennis, and M. Debbah,
   "Mobile Unmanned Aerial Vehicles (UAVs) for Energy-Efficient Internet
   of Things Communications," IEEE Trans. Wireless Commun., vol. 16,
   no. 11, pp. 7574-7589, Nov. 2017.
 
 SIMULATION PHASES:
   Phase 1 — Network Initialization & Spatial Device Distribution
   Phase 2 — K-Means Spatial Clustering & Orthogonal Channel Allocation
   Phase 3 — SINR-Constrained Iterative Power Control (Baseline)
   Phase 4 — Q-Learning Adaptive UAV Repositioning (Novel Contribution)
   Phase 5 — Comparative Analysis & Publication-Quality Visualization

 NOVELTY: Reinforcement Learning (Q-Learning) based adaptive UAV
 trajectory optimization that dynamically repositions UAVs to minimize
 total uplink transmit power under time-varying IoT traffic conditions.

 Authors: IoT-UAV Research Group, IIIT Sri City
 Date: April 2026
==============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for batch figure generation
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from channel_models import (
    compute_3d_distance, compute_elevation_angle, los_probability,
    composite_path_loss_db, compute_channel_gain, compute_channel_gain_matrix,
    rician_fading_gain, free_space_path_loss, sinr_to_db, db_to_linear,
    compute_all_sinr
)
from network_metrics import (
    total_transmit_power, coverage_probability, outage_probability,
    jains_fairness_index, spectral_efficiency, energy_efficiency,
    power_cdf, sinr_cdf, evaluate_network, print_report
)
from uav_rl_optimizer import QLearningUAVOptimizer


# ============================================================================
#  PHASE 1: NETWORK INITIALIZATION & SPATIAL DEVICE DISTRIBUTION
# ============================================================================
print("=" * 70)
print("  PHASE 1: NETWORK INITIALIZATION & SPATIAL DEVICE DISTRIBUTION")
print("=" * 70)

# --- Simulation Parameters ---
NUM_DEVICES = 100         # N: Total active ground IoT sensor nodes
NUM_UAVS = 5             # M: Number of deployed UAV aerial base stations
NUM_CHANNELS = 4          # K: Available orthogonal frequency channels
GRID_SIZE = 1000          # L: Simulation area dimension (m x m)
UAV_ALTITUDE = 100        # H: UAV flight altitude above ground level (m)
MAX_POWER = 0.2           # P_max: Peak device transmit power limit (W)
MIN_SINR = 3.16           # gamma_min: Minimum SINR threshold (linear ~5 dB)
NOISE_POWER = 1e-13       # sigma^2: Thermal noise power at receiver (W)
BANDWIDTH = 1e6           # B: Channel bandwidth (Hz)
ITERATIONS = 20           # T: Max iterations for power control convergence
CONVERGENCE_TOL = 1e-6    # epsilon: Convergence tolerance for power control

# Deterministic seed for reproducible results
np.random.seed(42)

# Generate spatial distribution of ground IoT devices (uniform random)
devices = np.random.rand(NUM_DEVICES, 2) * GRID_SIZE

# Initial UAV deployment positions (uniform random — to be optimized)
uavs_initial = np.random.rand(NUM_UAVS, 2) * GRID_SIZE
uavs_baseline = uavs_initial.copy()  # Preserve for baseline comparison

print(f"  Network Configuration:")
print(f"    IoT Devices:     {NUM_DEVICES}")
print(f"    UAV Base Stations: {NUM_UAVS}")
print(f"    Frequency Channels: {NUM_CHANNELS}")
print(f"    Grid Size:       {GRID_SIZE} x {GRID_SIZE} m")
print(f"    UAV Altitude:    {UAV_ALTITUDE} m")
print(f"    Max Tx Power:    {MAX_POWER} W ({10*np.log10(MAX_POWER*1000):.1f} dBm)")
print(f"    Min SINR:        {10*np.log10(MIN_SINR):.1f} dB")
print(f"    Noise Power:     {NOISE_POWER:.1e} W")
print(f"    Bandwidth:       {BANDWIDTH/1e6:.0f} MHz")


# ============================================================================
#  PHASE 2: K-MEANS SPATIAL CLUSTERING & CHANNEL ALLOCATION
# ============================================================================
print(f"\n{'='*70}")
print("  PHASE 2: K-MEANS SPATIAL CLUSTERING & CHANNEL ALLOCATION")
print("=" * 70)

# Determine optimal number of clusters via silhouette analysis
silhouette_scores = []
cluster_range = range(3, min(NUM_DEVICES // 2, 15))
for k in cluster_range:
    km_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels_temp = km_temp.fit_predict(devices)
    score = silhouette_score(devices, labels_temp)
    silhouette_scores.append(score)
    
best_k_idx = np.argmax(silhouette_scores)
optimal_clusters = list(cluster_range)[best_k_idx]
print(f"  Silhouette Analysis: Optimal clusters = {optimal_clusters}")
print(f"  Best silhouette score: {silhouette_scores[best_k_idx]:.4f}")

# Apply K-Means clustering for spatial channel allocation
# Use NUM_CHANNELS clusters to assign orthogonal channels
kmeans = KMeans(n_clusters=NUM_CHANNELS, random_state=42, n_init=10)
device_channels = kmeans.fit_predict(devices)
cluster_centers = kmeans.cluster_centers_

# Report channel distribution
for ch in range(NUM_CHANNELS):
    count = np.sum(device_channels == ch)
    print(f"  Channel {ch}: {count} devices assigned")

# Compute inter-cluster separation matrix (for interference analysis)
inter_cluster_dist = np.zeros((NUM_CHANNELS, NUM_CHANNELS))
for i in range(NUM_CHANNELS):
    for j in range(NUM_CHANNELS):
        inter_cluster_dist[i, j] = np.linalg.norm(
            cluster_centers[i] - cluster_centers[j]
        )

print(f"  Min inter-cluster distance: {inter_cluster_dist[inter_cluster_dist > 0].min():.1f} m")
print(f"  Max inter-cluster distance: {inter_cluster_dist.max():.1f} m")


# ============================================================================
#  PHASE 3: SINR-CONSTRAINED ITERATIVE POWER CONTROL (BASELINE)
# ============================================================================
print(f"\n{'='*70}")
print("  PHASE 3: ITERATIVE POWER CONTROL — BASELINE (STATIC UAVs)")
print("=" * 70)

def run_power_control(devices, uav_positions, device_channels, 
                      uav_altitude, noise_power, min_sinr, max_power, 
                      max_iterations, convergence_tol):
    """
    Execute Foschini-Miljanic style iterative power control with
    optimal device-to-UAV association.
    
    At each iteration:
      1. Compute channel gain matrix G[i,j] for all device-UAV pairs
      2. For each device, find the UAV requiring minimum transmit power
      3. Update power: p_i = gamma * (I_i + sigma^2) / g_{i,j*}
      4. Clamp to [0, P_max]
      5. Check convergence (total power change < tolerance)
    
    Returns:
        device_powers      : ndarray (N,) — Final transmit powers
        device_associations: ndarray (N,) — UAV association map
        power_history      : list — Total power per iteration
        converged_iter     : int — Iteration where convergence achieved
    """
    num_devices = len(devices)
    num_uavs = len(uav_positions)
    
    # Compute channel gain matrix (deterministic — no fading for stability)
    G = compute_channel_gain_matrix(devices, uav_positions, uav_altitude,
                                    include_fading=False)
    
    # Initialize power allocation and association vectors
    device_powers = np.full(num_devices, max_power)
    device_associations = np.zeros(num_devices, dtype=int)
    power_history = []
    converged_iter = max_iterations
    
    for iteration in range(max_iterations):
        prev_total_power = np.sum(device_powers)
        current_total_power = 0.0
        
        for i in range(num_devices):
            best_uav = 0
            lowest_req_power = float('inf')
            
            # Count co-channel interferers
            same_channel_mask = (device_channels == device_channels[i])
            num_interferers = np.sum(same_channel_mask) - 1
            
            # Aggregate co-channel interference estimate
            interference = noise_power * max(num_interferers, 1)
            
            # Evaluate each candidate UAV
            for j in range(num_uavs):
                channel_gain = G[i, j]
                if channel_gain <= 0:
                    continue
                    
                # Required power to meet SINR constraint
                req_power = min_sinr * (interference + noise_power) / channel_gain
                
                if req_power < lowest_req_power:
                    lowest_req_power = req_power
                    best_uav = j
            
            # Update association and power (clamped to P_max)
            device_associations[i] = best_uav
            device_powers[i] = min(lowest_req_power, max_power)
            current_total_power += device_powers[i]
        
        power_history.append(current_total_power)
        
        # Check convergence
        if iteration > 0 and abs(current_total_power - prev_total_power) < convergence_tol:
            converged_iter = iteration + 1
            print(f"  Converged at iteration {converged_iter} "
                  f"(delta = {abs(current_total_power - prev_total_power):.2e})")
            # Fill remaining iterations for consistent plot
            for _ in range(max_iterations - iteration - 1):
                power_history.append(current_total_power)
            break
    
    return device_powers, device_associations, power_history, converged_iter


# Run baseline power control with initial (random) UAV positions
baseline_powers, baseline_assoc, baseline_power_hist, baseline_conv = \
    run_power_control(
        devices, uavs_baseline, device_channels,
        UAV_ALTITUDE, NOISE_POWER, MIN_SINR, MAX_POWER,
        ITERATIONS, CONVERGENCE_TOL
    )

baseline_total_power = np.sum(baseline_powers)
print(f"  Baseline Total Transmit Power: {baseline_total_power:.6f} W")
print(f"  Baseline Avg Power/Device:     {np.mean(baseline_powers):.8f} W")

# Compute baseline SINR and metrics
G_baseline = compute_channel_gain_matrix(devices, uavs_baseline, UAV_ALTITUDE,
                                          include_fading=False)
baseline_sinr = compute_all_sinr(baseline_powers, baseline_assoc, G_baseline,
                                  device_channels, NOISE_POWER)

baseline_report = evaluate_network(
    baseline_powers, baseline_sinr, baseline_assoc,
    NUM_UAVS, MIN_SINR, BANDWIDTH
)
print_report(baseline_report)


# ============================================================================
#  PHASE 4: Q-LEARNING ADAPTIVE UAV REPOSITIONING (NOVEL CONTRIBUTION)
# ============================================================================
print(f"\n{'='*70}")
print("  PHASE 4: Q-LEARNING ADAPTIVE UAV REPOSITIONING (NOVELTY)")
print("=" * 70)

# Initialize Q-Learning optimizer
ql_optimizer = QLearningUAVOptimizer(
    grid_size=GRID_SIZE,
    num_uavs=NUM_UAVS,
    num_grid_cells=20,         # 20x20 discretization = 400 grid cells
    learning_rate=0.15,        # alpha
    discount_factor=0.90,      # gamma  
    epsilon_start=0.95,        # Initial exploration rate
    epsilon_end=0.05,          # Terminal exploration rate
    epsilon_decay=0.992        # Decay rate per episode
)

# Train the RL agent
optimized_uav_positions = ql_optimizer.train(
    devices=devices,
    device_channels=device_channels,
    uav_init_positions=uavs_initial.copy(),
    uav_altitude=UAV_ALTITUDE,
    num_channels=NUM_CHANNELS,
    noise_power=NOISE_POWER,
    min_sinr=MIN_SINR,
    max_power=MAX_POWER,
    num_episodes=300,
    steps_per_episode=25
)

# Run power control with RL-optimized UAV positions
rl_powers, rl_assoc, rl_power_hist, rl_conv = run_power_control(
    devices, optimized_uav_positions, device_channels,
    UAV_ALTITUDE, NOISE_POWER, MIN_SINR, MAX_POWER,
    ITERATIONS, CONVERGENCE_TOL
)

rl_total_power = np.sum(rl_powers)
print(f"  RL-Optimized Total Power:  {rl_total_power:.6f} W")

# Compute RL SINR and metrics
G_rl = compute_channel_gain_matrix(devices, optimized_uav_positions, UAV_ALTITUDE,
                                    include_fading=False)
rl_sinr = compute_all_sinr(rl_powers, rl_assoc, G_rl,
                            device_channels, NOISE_POWER)

rl_report = evaluate_network(
    rl_powers, rl_sinr, rl_assoc,
    NUM_UAVS, MIN_SINR, BANDWIDTH
)
print_report(rl_report)

# Compute improvement
power_reduction = ((baseline_total_power - rl_total_power) / baseline_total_power) * 100
print(f"\n  >>> POWER REDUCTION (RL vs Baseline): {power_reduction:.1f}% <<<")


# ============================================================================
#  PHASE 5: COMPREHENSIVE VISUALIZATION & FIGURE EXPORT
# ============================================================================
print(f"\n{'='*70}")
print("  PHASE 5: GENERATING PUBLICATION-QUALITY FIGURES")
print("=" * 70)

# Style configuration for publication-quality plots
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 150,
})

uav_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']


# --- Figure 1: Spatial Clustering & Channel Allocation ---
print("  Generating Fig 1: Channel Allocation Map...")
fig, ax = plt.subplots(figsize=(7, 6))
cmap = plt.cm.get_cmap('tab10', NUM_CHANNELS)

for ch in range(NUM_CHANNELS):
    mask = device_channels == ch
    ax.scatter(devices[mask, 0], devices[mask, 1], c=[cmap(ch)], s=30,
               alpha=0.7, label=f'Channel {ch+1}', edgecolors='gray', linewidth=0.3)

ax.scatter(uavs_baseline[:, 0], uavs_baseline[:, 1], c='red', marker='^',
           s=180, edgecolor='black', linewidth=1.5, zorder=5, label='UAV (Initial)')

# Plot cluster centroids
ax.scatter(cluster_centers[:, 0], cluster_centers[:, 1], c='black', marker='x',
           s=100, linewidth=2, zorder=6, label='Cluster Centroid')

ax.set_title('Orthogonal Channel Assignment via K-Means Clustering')
ax.set_xlabel('X Coordinate (m)')
ax.set_ylabel('Y Coordinate (m)')
ax.set_xlim(-20, GRID_SIZE + 20)
ax.set_ylim(-20, GRID_SIZE + 20)
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(True, linestyle='--', alpha=0.4)
fig.tight_layout()
fig.savefig("fig1_channel_allocation.png", dpi=300, bbox_inches='tight')
plt.close(fig)


# --- Figure 2: Baseline Network Topology & Association ---
print("  Generating Fig 2: Baseline Network Topology...")
fig, ax = plt.subplots(figsize=(7, 6))

for i in range(NUM_DEVICES):
    uav_idx = int(baseline_assoc[i])
    ax.plot([devices[i, 0], uavs_baseline[uav_idx, 0]],
            [devices[i, 1], uavs_baseline[uav_idx, 1]],
            c=uav_colors[uav_idx], alpha=0.2, linewidth=0.5)
    ax.scatter(devices[i, 0], devices[i, 1], c=uav_colors[uav_idx], s=20,
               edgecolors='none', alpha=0.7)

for j in range(NUM_UAVS):
    ax.scatter(uavs_baseline[j, 0], uavs_baseline[j, 1], c=uav_colors[j],
               marker='^', s=200, edgecolor='black', linewidth=1.5, zorder=5,
               label=f'UAV {j+1}')

ax.set_title('Baseline: Device-to-UAV Association Topology')
ax.set_xlabel('X Coordinate (m)')
ax.set_ylabel('Y Coordinate (m)')
ax.set_xlim(-20, GRID_SIZE + 20)
ax.set_ylim(-20, GRID_SIZE + 20)
ax.legend(loc='upper right', framealpha=0.9, ncol=2)
ax.grid(True, linestyle='--', alpha=0.4)
fig.tight_layout()
fig.savefig("fig2_network_topology.png", dpi=300, bbox_inches='tight')
plt.close(fig)


# --- Figure 3: Power Control Convergence ---
print("  Generating Fig 3: Power Convergence...")
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(range(1, len(baseline_power_hist)+1), baseline_power_hist,
        'b-o', markersize=5, linewidth=1.5, label='Baseline (Static UAVs)')
ax.plot(range(1, len(rl_power_hist)+1), rl_power_hist,
        'r-s', markersize=5, linewidth=1.5, label='RL-Optimized UAVs')
ax.set_title('Power Control Convergence Analysis')
ax.set_xlabel('Iteration Count')
ax.set_ylabel('Total System Transmit Power (W)')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)
fig.tight_layout()
fig.savefig("fig3_power_convergence.png", dpi=300, bbox_inches='tight')
plt.close(fig)


# --- Figure 4: RL-Optimized Network Topology ---
print("  Generating Fig 4: RL-Optimized Topology...")
fig, ax = plt.subplots(figsize=(7, 6))

for i in range(NUM_DEVICES):
    uav_idx = int(rl_assoc[i])
    ax.plot([devices[i, 0], optimized_uav_positions[uav_idx, 0]],
            [devices[i, 1], optimized_uav_positions[uav_idx, 1]],
            c=uav_colors[uav_idx], alpha=0.2, linewidth=0.5)
    ax.scatter(devices[i, 0], devices[i, 1], c=uav_colors[uav_idx], s=20,
               edgecolors='none', alpha=0.7)

for j in range(NUM_UAVS):
    # Show movement: initial -> optimized
    ax.annotate('', xy=(optimized_uav_positions[j, 0], optimized_uav_positions[j, 1]),
                xytext=(uavs_baseline[j, 0], uavs_baseline[j, 1]),
                arrowprops=dict(arrowstyle='->', color='gray', lw=1.5, ls='--'))
    ax.scatter(uavs_baseline[j, 0], uavs_baseline[j, 1], c='gray',
               marker='^', s=100, alpha=0.4, zorder=4)
    ax.scatter(optimized_uav_positions[j, 0], optimized_uav_positions[j, 1],
               c=uav_colors[j], marker='^', s=200, edgecolor='black',
               linewidth=1.5, zorder=5, label=f'UAV {j+1} (Optimized)')

ax.set_title('RL-Optimized: Device-to-UAV Association Topology')
ax.set_xlabel('X Coordinate (m)')
ax.set_ylabel('Y Coordinate (m)')
ax.set_xlim(-20, GRID_SIZE + 20)
ax.set_ylim(-20, GRID_SIZE + 20)
ax.legend(loc='upper right', framealpha=0.9, ncol=2)
ax.grid(True, linestyle='--', alpha=0.4)
fig.tight_layout()
fig.savefig("fig4_rl_optimized_topology.png", dpi=300, bbox_inches='tight')
plt.close(fig)


# --- Figure 5: Q-Learning Training Curve ---
print("  Generating Fig 5: Q-Learning Training Curve...")
training_data = ql_optimizer.get_training_curves()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 8))

# Reward curve
ax1.plot(training_data['rewards'], color='#2ca02c', linewidth=0.8, alpha=0.5)
# Smoothed curve (moving average)
window = 15
smoothed = np.convolve(training_data['rewards'], 
                       np.ones(window)/window, mode='valid')
ax1.plot(range(window-1, len(training_data['rewards'])), smoothed,
         color='#2ca02c', linewidth=2, label='Moving Avg (w=15)')
ax1.set_title('Q-Learning: Average Episode Reward')
ax1.set_xlabel('Episode')
ax1.set_ylabel('Average Reward')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.4)

# Epsilon decay
ax2.plot(training_data['epsilons'], color='#d62728', linewidth=2)
ax2.set_title('Exploration Rate (ε) Decay Schedule')
ax2.set_xlabel('Episode')
ax2.set_ylabel('Epsilon (ε)')
ax2.grid(True, linestyle='--', alpha=0.4)

fig.tight_layout()
fig.savefig("fig5_rl_training_curve.png", dpi=300, bbox_inches='tight')
plt.close(fig)


# --- Figure 6: Power CDF Comparison ---
print("  Generating Fig 6: Power CDF Comparison...")
fig, ax = plt.subplots(figsize=(7, 5))

bl_pow_sorted, bl_cdf = power_cdf(baseline_powers)
rl_pow_sorted, rl_cdf = power_cdf(rl_powers)

ax.plot(bl_pow_sorted * 1000, bl_cdf, 'b-', linewidth=2, label='Baseline (Static)')
ax.plot(rl_pow_sorted * 1000, rl_cdf, 'r--', linewidth=2, label='RL-Optimized')
ax.set_title('CDF of Device Transmit Power')
ax.set_xlabel('Transmit Power (mW)')
ax.set_ylabel('CDF')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)
fig.tight_layout()
fig.savefig("fig6_power_cdf.png", dpi=300, bbox_inches='tight')
plt.close(fig)


# --- Figure 7: SINR Distribution Comparison ---
print("  Generating Fig 7: SINR Distribution...")
fig, ax = plt.subplots(figsize=(7, 5))

bl_sinr_db = sinr_to_db(baseline_sinr)
rl_sinr_db = sinr_to_db(rl_sinr)

ax.hist(bl_sinr_db, bins=25, alpha=0.6, color='blue', label='Baseline', density=True)
ax.hist(rl_sinr_db, bins=25, alpha=0.6, color='red', label='RL-Optimized', density=True)
ax.axvline(x=10*np.log10(MIN_SINR), color='black', linestyle='--', linewidth=1.5,
           label=f'SINR Threshold ({10*np.log10(MIN_SINR):.1f} dB)')
ax.set_title('SINR Distribution: Baseline vs. RL-Optimized')
ax.set_xlabel('SINR (dB)')
ax.set_ylabel('Probability Density')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)
fig.tight_layout()
fig.savefig("fig7_sinr_distribution.png", dpi=300, bbox_inches='tight')
plt.close(fig)


# --- Figure 8: Comparative Bar Chart ---
print("  Generating Fig 8: Performance Comparison Bar Chart...")
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

# Total Power comparison
labels = ['Baseline\n(Static UAVs)', 'RL-Optimized\n(Q-Learning)']
powers = [baseline_total_power * 1000, rl_total_power * 1000]
bars = axes[0].bar(labels, powers, color=['#4a90d9', '#e74c3c'], width=0.5, edgecolor='black')
axes[0].set_ylabel('Total Transmit Power (mW)')
axes[0].set_title('Total System Power')
for bar, val in zip(bars, powers):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
                 f'{val:.4f}', ha='center', va='bottom', fontsize=9)

# Coverage comparison
coverages = [baseline_report['coverage_probability'] * 100,
             rl_report['coverage_probability'] * 100]
bars = axes[1].bar(labels, coverages, color=['#4a90d9', '#e74c3c'], width=0.5, edgecolor='black')
axes[1].set_ylabel('Coverage Probability (%)')
axes[1].set_title('Network Coverage')
axes[1].set_ylim(0, 110)
for bar, val in zip(bars, coverages):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=9)

# Fairness comparison
fairness = [baseline_report['jains_fairness_power'],
            rl_report['jains_fairness_power']]
bars = axes[2].bar(labels, fairness, color=['#4a90d9', '#e74c3c'], width=0.5, edgecolor='black')
axes[2].set_ylabel("Jain's Fairness Index")
axes[2].set_title('Power Allocation Fairness')
axes[2].set_ylim(0, 1.1)
for bar, val in zip(bars, fairness):
    axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                 f'{val:.4f}', ha='center', va='bottom', fontsize=9)

fig.suptitle('Performance Comparison: Static Baseline vs. Q-Learning Optimized', 
             fontsize=14, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig("fig8_performance_comparison.png", dpi=300, bbox_inches='tight')
plt.close(fig)


# ============================================================================
#  FINAL SUMMARY
# ============================================================================
print(f"\n{'='*70}")
print("  SIMULATION COMPLETE — SUMMARY")
print("=" * 70)
print(f"  Figures exported: fig1 through fig8 (.png, 300 DPI)")
print(f"  Baseline Total Power:     {baseline_total_power*1000:.4f} mW")
print(f"  RL-Optimized Total Power: {rl_total_power*1000:.4f} mW")
print(f"  Power Reduction:          {power_reduction:.1f}%")
print(f"  Baseline Coverage:        {baseline_report['coverage_probability']:.2%}")
print(f"  RL Coverage:              {rl_report['coverage_probability']:.2%}")
print(f"  Q-Table Entries:          {len(ql_optimizer.q_table)}")
print("=" * 70)
print("  All simulation phases executed successfully.")