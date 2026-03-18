# src/training/train_energy.py
#
# Model: Bidirectional LSTM
#
# Why Bidirectional LSTM over regular LSTM or Transformer?
# - Energy load has strong temporal dependencies in BOTH directions
#   within the 48h window — morning load depends on yesterday evening,
#   and evening load depends on this morning's pattern
# - Bidirectional processes the sequence forward AND backward,
#   capturing these dependencies better than unidirectional LSTM
# - Transformers would work but require 10× more data and compute
#   for marginal gain on this dataset size
#
# Architecture:
#   Input (48, 24) → BiLSTM(128) → Dropout → BiLSTM(64) → Dropout
#   → Dense(32) → Dense(1)
#
# Two BiLSTM layers:
#   First layer: learns low-level temporal patterns (hour-by-hour changes)
#   Second layer: learns high-level patterns (daily cycles, trend shifts)

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
    BatchNormalization,
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import json
import os

os.makedirs("models", exist_ok=True)

# Reproducibility
tf.random.set_seed(42)
np.random.seed(42)


def load_energy_data():
    X = np.load("data/processed/energy/X_energy.npy")
    y = np.load("data/processed/energy/y_energy.npy")
    print(f"Loaded: X={X.shape}, y={y.shape}")
    print(f"X: mean={X.mean():.3f}, std={X.std():.3f}")
    print(f"y: min={y.min():.4f}, mean={y.mean():.4f}, max={y.max():.4f}")
    return X, y


def build_model(n_timesteps: int, n_features: int) -> tf.keras.Model:
    """
    Bidirectional LSTM architecture.

    Input shape:  (batch, 48, 24)  — 48 hours × 24 features
    Output shape: (batch, 1)       — next hour's normalised load

    Architecture decisions:
    - BatchNormalization after each LSTM: stabilises training,
      allows higher learning rate, reduces epochs needed
    - Dropout(0.3): prevents memorising specific city/date patterns
    - return_sequences=True on first LSTM: passes full sequence
      to second LSTM so it can learn patterns across the full 48h
    - return_sequences=False on second: collapses to single vector
      before dense layers
    """
    model = Sequential(
        [
            # Layer 1: BiLSTM — learns hourly temporal patterns
            Bidirectional(
                LSTM(128, return_sequences=True), input_shape=(n_timesteps, n_features)
            ),
            BatchNormalization(),
            Dropout(0.3),
            # Layer 2: BiLSTM — learns daily cycle patterns
            Bidirectional(LSTM(64, return_sequences=False)),
            BatchNormalization(),
            Dropout(0.3),
            # Dense head
            Dense(32, activation="relu"),
            Dropout(0.2),
            Dense(1, activation="linear"),  # linear output for regression
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="huber",  # Huber loss: MAE for large errors, MSE for small
        # more robust than pure MSE to occasional load spikes
        metrics=["mae"],
    )

    model.summary()
    return model


def train_energy_model(X: np.ndarray, y: np.ndarray):
    # ── Train / val / test split ─────────────────────────────────────
    # For time-series: split chronologically, not randomly
    # Random splits would leak future data into training
    n = len(X)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    n_timesteps, n_features = X.shape[1], X.shape[2]
    model = build_model(n_timesteps, n_features)

    # ── Callbacks ────────────────────────────────────────────────────
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=15,  # stop after 15 epochs of no improvement
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,  # halve learning rate on plateau
            patience=7,
            min_lr=1e-6,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath="models/energy_model_best.h5",
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
    ]

    # ── Training ─────────────────────────────────────────────────────
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=256,  # larger batch = more stable gradients
        callbacks=callbacks,
        verbose=1,
    )

    # ── Test set evaluation ──────────────────────────────────────────
    y_pred = model.predict(X_test, batch_size=512).flatten()

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\n── Test Set Metrics ────────────────────────────────")
    print(f"MAE:  {mae:.4f}  (normalised load units, 0–1 scale)")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²:   {r2:.4f}   (>0.90 = excellent for load forecasting)")

    # Convert back to MW for interpretability
    # Use London scaler as reference (others are similar scale)
    london_scaler = joblib.load("models/energy_load_scaler_london.pkl")
    mae_mw = london_scaler.inverse_transform([[mae]])[0][0]
    rmse_mw = london_scaler.inverse_transform([[rmse]])[0][0]
    print(f"\nApprox in MW (London scale reference):")
    print(f"  MAE:  ~{mae_mw:.0f} MW")
    print(f"  RMSE: ~{rmse_mw:.0f} MW")

    return model, history, {"mae": mae, "rmse": rmse, "r2": r2}


def save_energy_model(model, history, metrics: dict):
    # Save final model
    model.save("models/energy_model.h5")

    # Save training history for plotting
    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv("models/energy_training_history.csv", index=False)

    metadata = {
        "model_type": "Bidirectional LSTM",
        "architecture": "BiLSTM(128) → BiLSTM(64) → Dense(32) → Dense(1)",
        "input_shape": [48, 24],
        "loss_function": "huber",
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "cities": ["London", "Berlin", "Paris"],
        "sequence_length": 48,
        "data_source": "OPSD real metered grid load",
    }
    with open("models/energy_model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n✅ Energy model saved:")
    print("   models/energy_model.h5")
    print("   models/energy_model_metadata.json")
    print("   models/energy_training_history.csv")


if __name__ == "__main__":
    X, y = load_energy_data()
    model, history, metrics = train_energy_model(X, y)
    save_energy_model(model, history, metrics)
