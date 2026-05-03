# ==========================================
# IoT Data Analytics: Energy Consumption
# Simulate power, detect peaks, ML trend
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -------------------------
# Step 1: Generate Data (Simulate Power)
# -------------------------
# Simulating 300 hours of smart meter data
time = np.arange(0, 300)

# Base consumption + daily cyclic variation (24-hour cycle) + standard noise
base_load = 200
cyclic_load = 50 * np.sin(2 * np.pi * time / 24)
noise = np.random.normal(0, 5, len(time))

power_consumption = base_load + cyclic_load + noise

# Simulate random anomalous "peak" loads (e.g., heavy machinery turned on)
np.random.seed(42) # For reproducible random spikes
peak_indices = np.random.choice(time, size=15, replace=False)
power_consumption[peak_indices] += np.random.uniform(60, 120, size=15)

data = pd.DataFrame({
    "Hour": time,
    "Power_kW": power_consumption
})

# -------------------------
# Step 2: Analytics (Detect Peak Loads)
# -------------------------
# Define a peak load dynamically as anything above the 90th percentile of usage
threshold = data["Power_kW"].quantile(0.90)
data["Is_Peak"] = data["Power_kW"] > threshold

# -------------------------
# Step 3: Optional ML Model (Regression)
# -------------------------
# Use Linear Regression to establish a baseline consumption trend over time
X = data[["Hour"]]
y = data["Power_kW"]

model = LinearRegression()
model.fit(X, y)

# Predict the trend line
data["Power_Trend_LR"] = model.predict(X)

# -------------------------
# Step 4: Visualization
# -------------------------
plt.figure(figsize=(12, 6))

# Plot 1: Actual Simulated Power Consumption
plt.plot(data["Hour"], data["Power_kW"], label="Simulated Power (kW)", color='steelblue', alpha=0.8)

# Plot 2: ML Trend Line
plt.plot(data["Hour"], data["Power_Trend_LR"], label="Trend (Linear Regression)", color='green', linestyle='--', linewidth=2)

# Plot 3: Highlight the Peak Loads
peaks = data[data["Is_Peak"]]
plt.scatter(peaks["Hour"], peaks["Power_kW"], color='red', label=f"Peak Loads (> {threshold:.1f} kW)", zorder=5)

# Formatting the chart
plt.xlabel("Time (Hours)")
plt.ylabel("Power Consumption (kW)")
plt.title("IoT Energy Analytics: Power Consumption & Peak Load Detection")
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()

# Show the plot
plt.show()

# Print a quick summary report
print("--- Energy Analytics Report ---")
print(f"Total Hours Monitored: {len(data)}")
print(f"Average Consumption: {data['Power_kW'].mean():.2f} kW")
print(f"Peak Load Threshold: {threshold:.2f} kW")
print(f"Number of Peak Events Detected: {len(peaks)}")
