# =========================
# IoT + ML Prediction Demo
# Linear Regression + LSTM
# =========================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------
# Step 1: Generate Data
# -------------------------
time = np.arange(0, 300)

temp = 25 + 5 * np.sin(time / 10) + np.random.normal(0, 0.5, len(time))
humidity = 60 + 10 * np.cos(time / 15) + np.random.normal(0, 1, len(time))

data = pd.DataFrame({
    "Time": time,
    "Temperature": temp,
    "Humidity": humidity
})

# -------------------------
# Step 2: Linear Regression
# -------------------------
from sklearn.linear_model import LinearRegression

# Use past values to predict next value
X = data[["Time"]]
y = data["Temperature"]

model = LinearRegression()
model.fit(X, y)

# Prediction
data["Temp_Pred_LR"] = model.predict(X)

# -------------------------
# Step 3: LSTM Model
# -------------------------
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# Normalize data
scaler = MinMaxScaler()
temp_scaled = scaler.fit_transform(data["Temperature"].values.reshape(-1,1))

# Create sequences
def create_dataset(dataset, time_step=10):
    X, Y = [], []
    for i in range(len(dataset)-time_step-1):
        X.append(dataset[i:(i+time_step), 0])
        Y.append(dataset[i + time_step, 0])
    return np.array(X), np.array(Y)

time_step = 10
X_lstm, y_lstm = create_dataset(temp_scaled, time_step)

# Reshape for LSTM
X_lstm = X_lstm.reshape(X_lstm.shape[0], X_lstm.shape[1], 1)

# Build LSTM
model_lstm = Sequential()
model_lstm.add(LSTM(50, return_sequences=False, input_shape=(time_step,1)))
model_lstm.add(Dense(1))

model_lstm.compile(optimizer='adam', loss='mean_squared_error')

# Train model
model_lstm.fit(X_lstm, y_lstm, epochs=5, batch_size=16, verbose=0)

# Predict
pred_lstm = model_lstm.predict(X_lstm)
pred_lstm = scaler.inverse_transform(pred_lstm)

# Align predictions
data["Temp_Pred_LSTM"] = np.nan
data.loc[time_step+1:, "Temp_Pred_LSTM"] = pred_lstm.flatten()

# -------------------------
# Step 4: Visualization
# -------------------------

# Plot 1: Linear Regression
plt.figure()
plt.plot(data["Time"], data["Temperature"], label="Actual Temp")
plt.plot(data["Time"], data["Temp_Pred_LR"], label="LR Prediction")
plt.xlabel("Time")
plt.ylabel("Temperature")
plt.title("Linear Regression Prediction")
plt.legend()
plt.grid()

# Plot 2: LSTM Prediction
plt.figure()
plt.plot(data["Time"], data["Temperature"], label="Actual Temp")
plt.plot(data["Time"], data["Temp_Pred_LSTM"], label="LSTM Prediction")
plt.xlabel("Time")
plt.ylabel("Temperature")
plt.title("LSTM Prediction")
plt.legend()
plt.grid()

# Plot 3: Humidity
plt.figure()
plt.plot(data["Time"], data["Humidity"], label="Humidity")
plt.xlabel("Time")
plt.ylabel("Humidity")
plt.title("Humidity Variation")
plt.legend()
plt.grid()

plt.show()
