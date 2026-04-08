"""
IoT Network Simulation: UAV-Assisted Uplink Power Control
Author: Venkat Rahul
Institution: IIIT Sri City

Description:
Simulates a multi-UAV environment serving ground IoT devices. Applies K-means 
clustering for spatial channel allocation to mitigate interference, followed by 
an iterative power control algorithm to optimize device-to-UAV association.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. SIMULATION PARAMETERS 

NUM_DEVICES = 100      # Total active ground IoT nodes
NUM_UAVS = 5           # Deployed aerial base stations
NUM_CHANNELS = 4       # Available orthogonal frequency channels
GRID_SIZE = 1000       # Simulation area dimensions (m)
MAX_POWER = 0.2        # P_max: Peak transmit power limit (Watts)
MIN_SINR = 3.16        # Gamma: SINR threshold (linear scale)
NOISE_POWER = 1e-13    # Sigma^2: Background noise floor
ITERATIONS = 10        # Convergence limit for power allocation

# Fixed seed for deterministic simulation output
np.random.seed(42)

# Initialize uniform random spatial distribution for nodes
devices = np.random.rand(NUM_DEVICES, 2) * GRID_SIZE
uavs = np.random.rand(NUM_UAVS, 2) * GRID_SIZE


# 2. SPATIAL CHANNEL ALLOCATION

# Mitigate co-channel interference by clustering proximate devices 
# into distinct orthogonal channel groups.
kmeans = KMeans(n_clusters=NUM_CHANNELS, random_state=42, n_init=10)
device_channels = kmeans.fit_predict(devices)


# 3. ITERATIVE POWER CONTROL & ASSOCIATION

# Initialize transmit power vector and association matrix
device_powers = np.full(NUM_DEVICES, MAX_POWER)
device_associations = np.zeros(NUM_DEVICES, dtype=int)
total_power_history = []

for iteration in range(ITERATIONS):
    current_total_power = 0
    
    for i in range(NUM_DEVICES):
        best_uav = -1
        lowest_req_power = float('inf')
        
        # Identify subset of active devices generating co-channel interference
        same_channel_mask = (device_channels == device_channels[i])
        interference_devices = np.where(same_channel_mask)[0]
        
        # Evaluate association cost for each candidate UAV
        for j in range(NUM_UAVS):
            # Compute Euclidean distance (2D plane approximation)
            dist = np.linalg.norm(devices[i] - uavs[j])
            dist = max(dist, 1.0) # Boundary check to prevent division by zero
            
            # Compute channel gain using standard free-space path loss model
            channel_gain = 1.0 / (dist**2)
            
            # Aggregate interference from shared-channel nodes
            interference = NOISE_POWER * len(interference_devices) 
            
            # Calculate P_req to satisfy the SINR constraint: 
            # P_req = Target_SINR * (Interference + Noise) / Channel_Gain
            req_power = MIN_SINR * (interference + NOISE_POWER) / channel_gain
            
            # Track optimal base station yielding minimum transmit power
            if req_power < lowest_req_power:
                lowest_req_power = req_power
                best_uav = j
                
        # Commit optimal association and update power levels (bounded by P_max)
        device_associations[i] = best_uav
        device_powers[i] = min(lowest_req_power, MAX_POWER)
        current_total_power += device_powers[i]
        
    # Log system-wide power consumption for convergence analysis
    total_power_history.append(current_total_power)


# 4. DATA VISUALIZATION AND EXPORT

# --- Figure 1: Spatial Clustering & Channel Allocation ---
plt.figure(figsize=(6, 5))
plt.scatter(devices[:, 0], devices[:, 1], c=device_channels, cmap='viridis', label='IoT Nodes')
plt.scatter(uavs[:, 0], uavs[:, 1], c='red', marker='^', s=100, label='UAV Relays')
plt.title('Orthogonal Channel Assignment via K-Means Clustering')
plt.xlabel('X Coordinate (m)')
plt.ylabel('Y Coordinate (m)')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("fig1_channel_allocation.png", dpi=300, bbox_inches='tight')
plt.close()

# --- Figure 2: Network Topology & Association ---
plt.figure(figsize=(6, 5))
colors = ['blue', 'orange', 'green', 'purple', 'cyan']

for i in range(NUM_DEVICES):
    uav_idx = device_associations[i]
    # Map uplink trajectories
    plt.plot([devices[i, 0], uavs[uav_idx, 0]], 
             [devices[i, 1], uavs[uav_idx, 1]], 
             c=colors[uav_idx], alpha=0.3, linewidth=0.5)
    plt.scatter(devices[i, 0], devices[i, 1], c=colors[uav_idx], s=20)

# Overlay aerial base stations
for j in range(NUM_UAVS):
    plt.scatter(uavs[j, 0], uavs[j, 1], c=colors[j], marker='^', s=150, edgecolor='black')

plt.title('Optimized Device-to-UAV Association Topology')
plt.xlabel('X Coordinate (m)')
plt.ylabel('Y Coordinate (m)')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("fig2_network_topology.png", dpi=300, bbox_inches='tight')
plt.close()

# --- Figure 3: Optimization Convergence Analysis ---
plt.figure(figsize=(6, 5))
plt.plot(range(1, ITERATIONS + 1), total_power_history, marker='o', linestyle='-', color='b')
plt.title('Algorithm Convergence: Total Transmit Power vs. Iterations')
plt.xlabel('Iteration Count')
plt.ylabel('System-Wide Transmit Power (W)')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("fig3_power_convergence.png", dpi=300, bbox_inches='tight')
plt.close()

print("Simulation executed successfully. Output figures exported.")