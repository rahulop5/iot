"""
IoT Network Simulation: Optimized Interactive Sandbox
Author: Venkat Rahul
Institution: IIIT Sri City
"""

import numpy as np
import matplotlib
matplotlib.use('Qt5Agg') 
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from sklearn.cluster import KMeans

# ==========================================
# 1. INITIAL SETUP & PARAMETERS
# ==========================================
NUM_DEVICES = 40       
NUM_UAVS = 3
NUM_CHANNELS = 4
GRID_SIZE = 1000
MIN_SINR = 3.16
NOISE_POWER = 1e-10

np.random.seed(42)
devices = np.random.rand(NUM_DEVICES, 2) * GRID_SIZE
uavs = np.random.rand(NUM_UAVS, 2) * GRID_SIZE

# --- THE CORRECTED SPATIAL CHANNEL ALLOCATION ---
# Create small neighborhoods (clusters)
NUM_CLUSTERS = NUM_DEVICES // NUM_CHANNELS
kmeans = KMeans(n_clusters=NUM_CLUSTERS, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(devices)

# Distribute orthogonal channels WITHIN the neighborhoods
device_channels = np.zeros(NUM_DEVICES, dtype=int)
for cluster_id in range(NUM_CLUSTERS):
    devices_in_cluster = np.where(cluster_labels == cluster_id)[0]
    for idx, device_idx in enumerate(devices_in_cluster):
        device_channels[device_idx] = idx % NUM_CHANNELS

# State Variables
is_orthogonal_active = False
dragging_uav_idx = None

# ==========================================
# 2. CORE MATHEMATICS & LOGIC
# ==========================================
def calculate_network_state():
    """Calculates device-to-UAV associations and total transmit power."""
    total_power = 0
    associations = []
    
    for i in range(NUM_DEVICES):
        best_uav = -1
        lowest_req_power = float('inf')
        
        # Interference logic
        if is_orthogonal_active:
            same_channel_mask = (device_channels == device_channels[i])
            interference_count = np.sum(same_channel_mask) - 1 # Exclude self
        else:
            interference_count = NUM_DEVICES - 1 # Everyone interferes
            
        interference = NOISE_POWER * interference_count
        
        # Find most energy-efficient UAV
        for j in range(NUM_UAVS):
            dist = np.linalg.norm(devices[i] - uavs[j])
            dist = max(dist, 10.0)  # Prevent division by zero
            channel_gain = 1.0 / (dist**2)
            
            req_power = MIN_SINR * (interference + NOISE_POWER) / channel_gain
            
            if req_power < lowest_req_power:
                lowest_req_power = req_power
                best_uav = j
                
        associations.append(best_uav)
        total_power += lowest_req_power
        
    return associations, total_power

# ==========================================
# 3. FAST RENDERING SETUP
# ==========================================
fig, ax = plt.subplots(figsize=(10, 8))
plt.subplots_adjust(bottom=0.2)

ax.set_title("Live IoT Network Optimization\nDrag the Red UAVs to recalculate power!", fontsize=14, pad=20)
ax.set_xlim(0, GRID_SIZE)
ax.set_ylim(0, GRID_SIZE)
ax.grid(True, linestyle='--', alpha=0.4)
ax.set_xlabel("X Coordinate (m)")
ax.set_ylabel("Y Coordinate (m)")

# Create static objects ONCE
uav_colors = ['blue', 'orange', 'purple']
lines = [ax.plot([], [], c='gray', alpha=0.3, linewidth=1)[0] for _ in range(NUM_DEVICES)]
device_scatter = ax.scatter(devices[:, 0], devices[:, 1], c='gray', s=30, zorder=2)
uav_scatter = ax.scatter(uavs[:, 0], uavs[:, 1], c=uav_colors, marker='^', s=250, edgecolor='black', zorder=5)

# Power text element
power_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=12, fontweight='bold', 
                     bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))

def draw_environment():
    """Updates only the data of existing objects (Super Fast)"""
    associations, total_power = calculate_network_state()
    
    # Update Text
    power_color = 'green' if is_orthogonal_active else 'red'
    power_text.set_text(f"Total Swarm Transmit Power:\n{total_power:.4f} Watts")
    power_text.set_color(power_color)

    # Update Lines and Device Colors
    current_device_colors = []
    for i in range(NUM_DEVICES):
        uav_idx = associations[i]
        
        # Update line coordinates
        lines[i].set_data([devices[i, 0], uavs[uav_idx, 0]], [devices[i, 1], uavs[uav_idx, 1]])
        lines[i].set_color(uav_colors[uav_idx])
        
        # Determine device color based on channel assignment
        if is_orthogonal_active:
            current_device_colors.append(plt.cm.viridis(device_channels[i] / (NUM_CHANNELS - 1)))
        else:
            current_device_colors.append('gray')

    # Apply new positions and colors
    device_scatter.set_color(current_device_colors)
    uav_scatter.set_offsets(uavs)
    fig.canvas.draw_idle()

# ==========================================
# 4. INTERACTIVE EVENT HANDLERS
# ==========================================
def on_press(event):
    global dragging_uav_idx
    if event.inaxes != ax: return
    for j in range(NUM_UAVS):
        dist = np.linalg.norm([event.xdata - uavs[j, 0], event.ydata - uavs[j, 1]])
        if dist < 40: 
            dragging_uav_idx = j
            break

def on_drag(event):
    if dragging_uav_idx is not None and event.inaxes == ax:
        uavs[dragging_uav_idx] = [event.xdata, event.ydata]
        draw_environment()

def on_release(event):
    global dragging_uav_idx
    dragging_uav_idx = None

def toggle_channels(event):
    global is_orthogonal_active
    is_orthogonal_active = not is_orthogonal_active
    btn_ax.set_title("Channels: ORTHOGONAL" if is_orthogonal_active else "Channels: SHARED", 
                     color='green' if is_orthogonal_active else 'red', fontsize=10)
    draw_environment()

fig.canvas.mpl_connect('button_press_event', on_press)
fig.canvas.mpl_connect('motion_notify_event', on_drag)
fig.canvas.mpl_connect('button_release_event', on_release)

btn_ax = plt.axes([0.3, 0.05, 0.4, 0.075])
btn_ax.set_title("Channels: SHARED", color='red', fontsize=10)
toggle_btn = Button(btn_ax, 'Toggle Orthogonal Channels')
toggle_btn.on_clicked(toggle_channels)

draw_environment()
plt.show()