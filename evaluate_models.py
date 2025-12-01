import os
import json
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import load_model

os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/screenshots", exist_ok=True)

# Load data
with open("data/raw_data.json") as f:
    data = json.load(f)

df = pd.DataFrame({
    'time': data['hourly']['time'],
    'temperature_2m': data['hourly']['temperature_2m']
})
df['time'] = pd.to_datetime(df['time'])
df = df.set_index('time').interpolate()

# Load models
mlp = load_model("mlp_model.keras")

# Preprocessing
scaler = MinMaxScaler()
temp_scaled = scaler.fit_transform(df[['temperature_2m']])

X, y = [], []
for i in range(24, len(temp_scaled)):
    X.append(temp_scaled[i-24:i, 0])
    y.append(temp_scaled[i, 0])
X, y = np.array(X), np.array(y)
X_lstm = X.reshape((X.shape[0], 24, 1))

train = int(len(X)*0.7)
val = int(len(X)*0.85)

X_test, y_test = X[val:], y[val:]

y_pred_mlp = mlp.predict(X_test)

# Reverse scale
y_true = scaler.inverse_transform(y_test.reshape(-1,1))
y_pred = scaler.inverse_transform(y_pred_mlp)

# Save S4 metrics
mae = mean_absolute_error(y_true, y_pred)
rmse = mean_squared_error(y_true, y_pred, squared=False)

with open("outputs/screenshots/S4_evaluation_metrics.txt", "w") as f:
    f.write(f"MLP: MAE={mae:.2f}, RMSE={rmse:.2f}\n")

# === FIGURE A0 ===
plt.figure(figsize=(5,2))
stats = df['temperature_2m'].describe()[['min','mean','max']]
stats.plot(kind='bar')
plt.title("Figure A0: Descriptive Statistics")
plt.savefig("outputs/figures/A0_descriptive_stats.png")

# === FIGURE A1 ===
plt.figure(figsize=(10,4))
plt.plot(df['temperature_2m'])
plt.title("Figure A1: Hourly Temperature Data")
plt.savefig("outputs/figures/A1_time_series.png")

# === etc. (A2–A5 similar code) ===
