"""
IoT Network Simulation: Interactive Drag-and-Drop Sandbox
Author: Venkat Rahul
Institution: IIIT Sri City

Description:
A live, interactive simulation. Drag the UAVs (Red Triangles) to see real-time 
network topology rewiring and power optimization. Toggle Orthogonal Channels 
to simulate the elimination of co-channel interference.
"""

import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')  # Force interactive window for Arch Linux
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from sklearn.cluster import KMeans

# ==========================================
# 1. INITIAL SETUP & PARAMETERS
# ==========================================
NUM_DEVICES = 40       # Reduced slightly for visual clarity while dragging
NUM_UAVS = 3
NUM_CHANNELS = 4
GRID_SIZE = 1000
MIN_SINR = 3.16
NOISE_POWER = 1e-10

np.random.seed(42)
devices = np.random.rand(NUM_DEVICES, 2) * GRID_SIZE
uavs = np.random.rand(NUM_UAVS, 2) * GRID_SIZE

# Pre-compute K-Means clusters for the orthogonal channel toggle
kmeans = KMeans(n_clusters=NUM_CHANNELS, random_state=42, n_init=10)
device_channels = kmeans.fit_predict(devices)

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
        
        # Interference logic: High if sharing 1 channel, Low if clustered (orthogonal)
        if is_orthogonal_active:
            same_channel_mask = (device_channels == device_channels[i])
            interference_count = np.sum(same_channel_mask) - 1 # Exclude self
        else:
            interference_count = NUM_DEVICES - 1 # Everyone interferes
            
        interference = NOISE_POWER * interference_count
        
        # Find most energy-efficient UAV
        for j in range(NUM_UAVS):
            dist = np.linalg.norm(devices[i] - uavs[j])
            dist = max(dist, 10.0)  # Prevent division by zero and extreme spikes
            channel_gain = 1.0 / (dist**2)
            
            req_power = MIN_SINR * (interference + NOISE_POWER) / channel_gain
            
            if req_power < lowest_req_power:
                lowest_req_power = req_power
                best_uav = j
                
        associations.append(best_uav)
        total_power += lowest_req_power
        
    return associations, total_power

# ==========================================
# 3. DRAWING & RENDERING
# ==========================================
fig, ax = plt.subplots(figsize=(10, 8))
plt.subplots_adjust(bottom=0.2) # Make room for the button

def draw_environment():
    """Renders the current state of the network."""
    ax.clear()
    associations, total_power = calculate_network_state()
    
    ax.set_title("Live IoT Network Optimization\nDrag the Red UAVs to recalculate power!", fontsize=14, pad=20)
    ax.set_xlim(0, GRID_SIZE)
    ax.set_ylim(0, GRID_SIZE)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_xlabel("X Coordinate (m)")
    ax.set_ylabel("Y Coordinate (m)")
    
    # Display the massive power difference
    power_color = 'green' if is_orthogonal_active else 'red'
    ax.text(0.02, 0.95, f"Total Swarm Transmit Power:\n{total_power:.4f} Watts", 
            transform=ax.transAxes, fontsize=12, fontweight='bold', 
            color=power_color, bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))

    # Visualizing the lines and devices
    uav_colors = ['blue', 'orange', 'purple']
    device_colors = device_channels if is_orthogonal_active else ['gray'] * NUM_DEVICES
    
    for i in range(NUM_DEVICES):
        uav_idx = associations[i]
        # Draw dynamic connection lines
        ax.plot([devices[i, 0], uavs[uav_idx, 0]], 
                [devices[i, 1], uavs[uav_idx, 1]], 
                c=uav_colors[uav_idx], alpha=0.3, linewidth=1)
        
        # Draw device (colored by channel if K-Means is active)
        c = device_colors[i] if is_orthogonal_active else 'gray'
        ax.scatter(devices[i, 0], devices[i, 1], c=c, cmap='viridis' if is_orthogonal_active else None, s=30, zorder=2)

    # Draw UAVs
    for j in range(NUM_UAVS):
        ax.scatter(uavs[j, 0], uavs[j, 1], c=uav_colors[j], marker='^', s=250, edgecolor='black', zorder=5)
        
    fig.canvas.draw_idle()

# ==========================================
# 4. INTERACTIVE EVENT HANDLERS
# ==========================================
def on_press(event):
    global dragging_uav_idx
    if event.inaxes != ax: return
    
    # Check if click is near any UAV (hitbox radius)
    for j in range(NUM_UAVS):
        dist = np.linalg.norm([event.xdata - uavs[j, 0], event.ydata - uavs[j, 1]])
        if dist < 40:  # 40 meters capture radius
            dragging_uav_idx = j
            break

def on_drag(event):
    if dragging_uav_idx is not None and event.inaxes == ax:
        # Update UAV coordinates to mouse cursor
        uavs[dragging_uav_idx] = [event.xdata, event.ydata]
        draw_environment()

def on_release(event):
    global dragging_uav_idx
    dragging_uav_idx = None

def toggle_channels(event):
    global is_orthogonal_active
    is_orthogonal_active = not is_orthogonal_active
    btn_ax.set_title("Channels: ORTHOGONAL (K-Means)" if is_orthogonal_active else "Channels: SHARED (High Interference)", 
                     color='green' if is_orthogonal_active else 'red', fontsize=10)
    draw_environment()

# Hook up the mouse events
fig.canvas.mpl_connect('button_press_event', on_press)
fig.canvas.mpl_connect('motion_notify_event', on_drag)
fig.canvas.mpl_connect('button_release_event', on_release)

# Add the UI Toggle Button
btn_ax = plt.axes([0.3, 0.05, 0.4, 0.075])
btn_ax.set_title("Channels: SHARED (High Interference)", color='red', fontsize=10)
toggle_btn = Button(btn_ax, 'Toggle Orthogonal Channels')
toggle_btn.on_clicked(toggle_channels)

# Initial draw
draw_environment()
plt.show()