import os
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.callbacks import EarlyStopping

os.makedirs("outputs/screenshots", exist_ok=True)

# === Load Data ===
with open("data/raw_data.json") as f:
    data = json.load(f)

df = pd.DataFrame({
    'time': data['hourly']['time'],
    'temperature_2m': data['hourly']['temperature_2m']
})
df['time'] = pd.to_datetime(df['time'])
df = df.set_index('time').interpolate()

# Save S2 dataset preview
with open("outputs/screenshots/S2_dataset_preview.txt", "w") as f:
    f.write(str(df.head()) + "\n\n")
    f.write(str(df.info()))

# === Preprocess ===
scaler = MinMaxScaler()
temps = scaler.fit_transform(df[['temperature_2m']])

X, y = [], []
for i in range(24, len(temps)):
    X.append(temps[i-24:i, 0])
    y.append(temps[i, 0])
X, y = np.array(X), np.array(y)
X_lstm = X.reshape((X.shape[0], 24, 1))

train = int(len(X)*0.7)
val = int(len(X)*0.85)

X_train, X_val = X[:train], X[train:val]
y_train, y_val = y[:train], y[train:val]
X_train_lstm, X_val_lstm = X_lstm[:train], X_lstm[train:val]

# === MLP ===
mlp = Sequential([
    Dense(64, activation='relu', input_dim=24),
    Dense(32, activation='relu'),
    Dense(1)
])
mlp.compile(optimizer='adam', loss='mse')

history_mlp = mlp.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30, batch_size=32, verbose=1,
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)]
)

# Save S3 training logs
with open("outputs/screenshots/S3_training_logs.txt", "w") as f:
    for epoch, loss in enumerate(history_mlp.history['loss'], start=1):
        f.write(f"Epoch {epoch}: loss={loss}, val_loss={history_mlp.history['val_loss'][epoch-1]}\n")

# === Save models ===
mlp.save("mlp_model.keras")
np.save("scaler.npy", scaler.scale_)
