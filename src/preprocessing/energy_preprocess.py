# src/preprocessing/energy_preprocess.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
import os

os.makedirs("data/processed/energy", exist_ok=True)
os.makedirs("models", exist_ok=True)

ENERGY_CITIES = ["London", "Berlin", "Paris"]
SEQUENCE_LENGTH = 48  # 48-hour lookback window for LSTM
BASE_TEMP = 18.0  # °C — standard HDD/CDD base


# ─────────────────────────────────────────────
# STEP 1: Load and validate per-city files
# ─────────────────────────────────────────────


def load_city_energy(city: str) -> pd.DataFrame:
    path = f"data/raw/energy/{city.lower()}_energy.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Energy file not found: {path}\n"
            "Run: python src/data_ingestion/fetch_energy_data.py"
        )
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(
        f"  {city}: {len(df):,} rows | "
        f"{df['timestamp'].min().date()} → {df['timestamp'].max().date()} | "
        f"load range: {df['energy_load_mw'].min():.0f}–"
        f"{df['energy_load_mw'].max():.0f} MW"
    )
    return df


def load_all_energy_data() -> pd.DataFrame:
    print("Loading energy data...")
    dfs = [load_city_energy(c) for c in ENERGY_CITIES]
    combined = pd.concat(dfs, ignore_index=True)
    print(f"Total: {len(combined):,} rows across {len(ENERGY_CITIES)} cities\n")
    return combined


# ─────────────────────────────────────────────
# STEP 2: Feature Engineering
#
# Energy load is driven by:
#
# 1. TEMPERATURE (strongest driver)
#    Heating Degree Hours (HDH): energy spent heating when cold
#    Cooling Degree Hours (CDH): energy spent cooling when hot
#    Both relative to base temp 18°C
#
# 2. TIME PATTERNS (second strongest)
#    Hour of day: morning and evening peaks
#    Day of week: weekdays > weekends
#    Month/Season: winter and summer peaks
#    All encoded cyclically (sin/cos) so boundaries wrap correctly
#
# 3. LAG FEATURES (autocorrelation)
#    Last hour's load is the single best predictor of this hour
#    Same hour yesterday: captures daily routine
#    Same hour last week: captures weekly routine
#
# 4. ROLLING AVERAGES (smoothed trend)
#    24-hour and 7-day rolling mean load
#    6-hour and 24-hour rolling temperature
# ─────────────────────────────────────────────


def engineer_energy_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Time decomposition
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["day_of_year"] = df["timestamp"].dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_workday"] = (df["day_of_week"] < 5).astype(int)

    # Cyclical encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    for city in ENERGY_CITIES:
        mask = df["city"] == city
        city_df = df.loc[mask].copy()

        # Heating and cooling degree hours
        df.loc[mask, "hdh"] = (BASE_TEMP - city_df["temperature"]).clip(lower=0)
        df.loc[mask, "cdh"] = (city_df["temperature"] - BASE_TEMP).clip(lower=0)

        # Lag features — autocorrelation in load
        df.loc[mask, "load_lag_1h"] = city_df["energy_load_mw"].shift(1)
        df.loc[mask, "load_lag_24h"] = city_df["energy_load_mw"].shift(24)
        df.loc[mask, "load_lag_168h"] = city_df["energy_load_mw"].shift(168)

        # Rolling load averages
        df.loc[mask, "load_rolling_24h"] = (
            city_df["energy_load_mw"].rolling(24, min_periods=1).mean()
        )
        df.loc[mask, "load_rolling_7d"] = (
            city_df["energy_load_mw"].rolling(24 * 7, min_periods=1).mean()
        )

        # Rolling temperature (buildings respond to avg temp, not instant temp)
        df.loc[mask, "temp_rolling_6h"] = (
            city_df["temperature"].rolling(6, min_periods=1).mean()
        )
        df.loc[mask, "temp_rolling_24h"] = (
            city_df["temperature"].rolling(24, min_periods=1).mean()
        )

    print(f"Feature engineering done: {df.shape[1]} total columns")
    return df


# ─────────────────────────────────────────────
# STEP 3: Build LSTM sequences
#
# LSTM expects: (samples, timesteps, features)
# We use a 48-hour lookback window:
# "Given the last 48 hours of conditions,
#  predict the energy load at hour t+1"
#
# Why 48 hours?
# - Captures two full daily cycles
# - Covers weekday→weekend transitions at boundaries
# - Validated as optimal window for short-term load forecasting
#   in multiple academic benchmarks
# ─────────────────────────────────────────────

FEATURE_COLS = [
    "temperature",
    "apparent_temp",
    "humidity",
    "wind_speed",
    "cloud_cover",
    "solar_radiation",
    "is_day",
    "hdh",
    "cdh",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_workday",
    "load_lag_1h",
    "load_lag_24h",
    "load_lag_168h",
    "load_rolling_24h",
    "load_rolling_7d",
    "temp_rolling_6h",
    "temp_rolling_24h",
]


def build_lstm_sequences(city_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    city_df = city_df.dropna(subset=FEATURE_COLS + ["energy_load_mw"])
    X_arr = city_df[FEATURE_COLS].values
    y_arr = city_df["energy_load_mw"].values

    X_seq, y_seq = [], []
    for i in range(SEQUENCE_LENGTH, len(X_arr)):
        X_seq.append(X_arr[i - SEQUENCE_LENGTH : i])
        y_seq.append(y_arr[i])

    return np.array(X_seq), np.array(y_seq)


def build_energy_dataset():
    raw = load_all_energy_data()
    featured = engineer_energy_features(raw)

    all_X, all_y = [], []

    # Scale load per city separately
    # (London MW values differ from Berlin MW values in scale)
    for city in ENERGY_CITIES:
        mask = featured["city"] == city
        city_df = featured.loc[mask].copy()

        load_scaler = MinMaxScaler()
        city_df["energy_load_mw"] = load_scaler.fit_transform(
            city_df[["energy_load_mw"]]
        )
        featured.loc[mask, "energy_load_mw"] = city_df["energy_load_mw"]
        joblib.dump(load_scaler, f"models/energy_load_scaler_{city.lower()}.pkl")

        X_seq, y_seq = build_lstm_sequences(city_df)
        all_X.append(X_seq)
        all_y.append(y_seq)
        print(f"  {city}: {X_seq.shape[0]:,} sequences built")

    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)

    # Scale input features across all cities together
    n_samples, n_steps, n_features = X_all.shape
    X_flat = X_all.reshape(-1, n_features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat).reshape(n_samples, n_steps, n_features)
    joblib.dump(scaler, "models/energy_feature_scaler.pkl")

    np.save("data/processed/energy/X_energy.npy", X_scaled)
    np.save("data/processed/energy/y_energy.npy", y_all)

    print(f"\n✅ Energy dataset ready")
    print(f"   X shape: {X_scaled.shape}  (samples × timesteps × features)")
    print(f"   y shape: {y_all.shape}")
    return X_scaled, y_all


if __name__ == "__main__":
    build_energy_dataset()
