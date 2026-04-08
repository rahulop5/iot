"""
IoT Network Simulation: Live Animated UAV-Assisted Power Control
Author: Venkat Rahul
Institution: IIIT Sri City
"""
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')  # <--- FORCE THE INTERACTIVE WINDOW
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from sklearn.cluster import KMeans

# ==========================================
# 1. SIMULATION PARAMETERS
# ==========================================
NUM_DEVICES = 100
NUM_UAVS = 5
NUM_CHANNELS = 4
GRID_SIZE = 1000
MAX_POWER = 0.2
MIN_SINR = 3.16
NOISE_POWER = 1e-13
ITERATIONS = 15  # Increased slightly so the animation runs a bit longer

np.random.seed(42)

# Generate coordinates
devices = np.random.rand(NUM_DEVICES, 2) * GRID_SIZE
uavs = np.random.rand(NUM_UAVS, 2) * GRID_SIZE

# Channel Allocation (K-Means)
kmeans = KMeans(n_clusters=NUM_CHANNELS, random_state=42, n_init=10)
device_channels = kmeans.fit_predict(devices)

# Initialize variables for the animation state
device_powers = np.full(NUM_DEVICES, MAX_POWER)
device_associations = np.zeros(NUM_DEVICES, dtype=int)
total_power_history = []

# ==========================================
# 2. SETTING UP THE LIVE FIGURE
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("UAV-Assisted IoT Network Optimization (Live Simulation)", fontsize=16)

colors = ['blue', 'orange', 'green', 'purple', 'cyan']

# ==========================================
# 3. THE ANIMATION UPDATE FUNCTION
# ==========================================
def update(frame):
    global device_powers, device_associations, total_power_history
    
    current_total_power = 0
    
    # Run ONE iteration of Algorithm 1
    for i in range(NUM_DEVICES):
        best_uav = -1
        lowest_req_power = float('inf')
        
        same_channel_mask = (device_channels == device_channels[i])
        interference_devices = np.where(same_channel_mask)[0]
        
        for j in range(NUM_UAVS):
            dist = np.linalg.norm(devices[i] - uavs[j])
            dist = max(dist, 1.0)
            channel_gain = 1.0 / (dist**2)
            interference = NOISE_POWER * len(interference_devices) 
            
            req_power = MIN_SINR * (interference + NOISE_POWER) / channel_gain
            
            if req_power < lowest_req_power:
                lowest_req_power = req_power
                best_uav = j
                
        device_associations[i] = best_uav
        device_powers[i] = min(lowest_req_power, MAX_POWER)
        current_total_power += device_powers[i]
        
    total_power_history.append(current_total_power)

    # --- Draw Left Panel: Network Topology ---
    ax1.clear()
    ax1.set_title(f"Dynamic Topology (Iteration {frame + 1})")
    ax1.set_xlabel("X Coordinate (m)")
    ax1.set_ylabel("Y Coordinate (m)")
    ax1.set_xlim(0, GRID_SIZE)
    ax1.set_ylim(0, GRID_SIZE)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # Draw connection lines and devices
    for i in range(NUM_DEVICES):
        uav_idx = device_associations[i]
        ax1.plot([devices[i, 0], uavs[uav_idx, 0]], 
                 [devices[i, 1], uavs[uav_idx, 1]], 
                 c=colors[uav_idx], alpha=0.3, linewidth=1.0)
        ax1.scatter(devices[i, 0], devices[i, 1], c=colors[uav_idx], s=20)

    # Draw UAVs
    for j in range(NUM_UAVS):
        ax1.scatter(uavs[j, 0], uavs[j, 1], c=colors[j], marker='^', s=150, edgecolor='black', zorder=5)

    # --- Draw Right Panel: Power Convergence ---
    ax2.clear()
    ax2.set_title("Algorithm 1: Real-Time Power Optimization")
    ax2.set_xlabel("Iteration Number")
    ax2.set_ylabel("Total Transmit Power (W)")
    ax2.set_xlim(0, ITERATIONS)
    # Dynamically scale Y axis based on max power at start
    ax2.set_ylim(0, max(total_power_history) * 1.1 if total_power_history else MAX_POWER * NUM_DEVICES)
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    # Plot the growing line graph
    ax2.plot(range(1, len(total_power_history) + 1), total_power_history, marker='o', linestyle='-', color='b')

# ==========================================
# 4. RUN THE ANIMATION
# ==========================================
# interval=500 means 500 milliseconds (half a second) between each iteration frame
ani = animation.FuncAnimation(fig, update, frames=ITERATIONS, interval=500, repeat=False)

plt.tight_layout()
plt.show()
