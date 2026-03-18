# src/preprocessing/heat_preprocess.py
#
# Key changes from previous version:
#   1. NDVI (vegetation proxy) added as a feature
#      Denser vegetation = lower Urban Heat Island intensity.
#      NDVI values sourced from MODIS satellite composites.
#      Dubai (0.04) has almost no vegetation — UHI effect is severe.
#      Singapore (0.45) has significant green cover — UHI is moderated.
#
#   2. Target shifted to 24-hour ahead forecast
#      Previous version: predict TODAY's heat index from TODAY's weather
#      (nowcasting — limited planning value)
#      New version: predict TOMORROW's heat index from TODAY's weather
#      (forecasting — actionable for urban planners and alert systems)
#      Implementation: shift heat_index target by -1 day per city.

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os

os.makedirs("data/processed/heat", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ── NDVI values (Normalized Difference Vegetation Index) ──────────────────
# Range 0–1. Higher = more vegetation = lower UHI intensity.
# Source: MODIS Terra MOD13A3 monthly composites, annual mean.
# These represent urban core NDVI, not regional average.
CITY_NDVI = {
    "Mumbai": 0.15,  # dense urban, limited green space
    "Chennai": 0.22,  # some coastal vegetation
    "Delhi": 0.18,  # highly urbanised, moderate parks
    "Bangkok": 0.28,  # urban canals + greenery moderate UHI
    "Jakarta": 0.25,  # urban forests partially preserved
    "Dubai": 0.04,  # desert city, almost no vegetation
    "Singapore": 0.45,  # extensive green corridor policy
    "London": 0.38,  # parks, Thames greenway, Hyde Park
}


# ─────────────────────────────────────────────
# STEP 1: Load raw data
# ─────────────────────────────────────────────


def load_raw_heat_data() -> pd.DataFrame:
    path = "data/raw/heat/all_cities_heat.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Raw heat data not found at {path}\n"
            "Run: python src/data_ingestion/fetch_heat_data.py"
        )
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    df["date"] = df["date"].dt.normalize()

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise ValueError(f"date column failed. Sample: {df['date'].head(3).tolist()}")

    print(f"Loaded {len(df):,} daily rows | Cities: {sorted(df['city'].unique())}")
    print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    return df


# ─────────────────────────────────────────────
# STEP 2: Compute Heat Index
#
# NOAA Rothfusz equation — standard meteorological formula.
# Valid when T > 27°C and RH > 40%.
# Below threshold: heat index = actual temperature.
# ─────────────────────────────────────────────


def compute_heat_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    T = df["temp_max"]
    Td = df["temp_min"]  # dewpoint proxy (conservative)

    RH = (
        100 * np.exp(17.625 * Td / (243.04 + Td)) / np.exp(17.625 * T / (243.04 + T))
    ).clip(0, 100)

    HI = (
        -8.78469475556
        + 1.61139411 * T
        + 2.33854883889 * RH
        - 0.14611605 * T * RH
        - 0.012308094 * T**2
        - 0.016424828 * RH**2
        + 0.002211732 * T**2 * RH
        + 0.00072546 * T * RH**2
        - 0.000003582 * T**2 * RH**2
    )

    df["heat_index"] = np.where(T > 27, HI, T).round(2)
    df["humidity_est"] = RH.round(2)

    df["heat_stress_level"] = pd.cut(
        df["heat_index"], bins=[-np.inf, 27, 32, 39, 51, np.inf], labels=[0, 1, 2, 3, 4]
    ).astype(int)

    return df


# ─────────────────────────────────────────────
# STEP 3: Feature Engineering
#
# NDVI is added as a static per-city feature.
# It interacts with temperature: high NDVI + high temp
# means the model learns that city is better insulated
# from heat extremes than a low-NDVI city at same temp.
# ─────────────────────────────────────────────


def engineer_heat_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for city in df["city"].unique():
        mask = df["city"] == city
        city_df = df.loc[mask].copy().reset_index(drop=True)
        idx = df.index[mask]

        # Rolling temperature
        for window in [3, 7, 14, 30]:
            df.loc[idx, f"temp_rolling_{window}d"] = (
                city_df["temp_mean"].rolling(window, min_periods=1).mean().values
            )
            df.loc[idx, f"hi_rolling_{window}d"] = (
                city_df["heat_index"].rolling(window, min_periods=1).mean().values
            )

        # Temperature anomaly vs 30-day baseline
        baseline = city_df["temp_mean"].rolling(30, min_periods=10).mean()
        df.loc[idx, "temp_anomaly"] = (city_df["temp_mean"] - baseline).round(3).values

        # Heatwave: 3+ consecutive days above 35°C
        above = (city_df["temp_max"] > 35).astype(int)
        df.loc[idx, "heatwave_flag"] = (
            above.rolling(3, min_periods=3).sum().ge(3).astype(int).values
        )

        streak = []
        count = 0
        for v in above:
            count = count + 1 if v else 0
            streak.append(count)
        df.loc[idx, "heatwave_streak"] = streak

        df.loc[idx, "diurnal_range"] = (
            city_df["temp_max"] - city_df["temp_min"]
        ).values
        df.loc[idx, "sunshine_hours"] = (
            (city_df["sunshine_duration_s"] / 3600).round(2).values
        )

        # ── NDVI: vegetation proxy for Urban Heat Island intensity ────────
        # Singapore (0.45) has significant canopy cover suppressing UHI.
        # Dubai (0.04) has virtually none — UHI amplifies heat index.
        df.loc[idx, "ndvi"] = CITY_NDVI.get(city, 0.20)

        # ── UHI intensity score ────────────────────────────────────────
        # Combines population density + inverse NDVI into a single signal.
        # High pop + low vegetation = high UHI intensity.
        # Normalised to 0–1 scale.
        pop = city_df["pop_density"].iloc[0]
        ndvi = CITY_NDVI.get(city, 0.20)
        # pop normalised by max observed (Jakarta 15900)
        # ndvi inverted so higher NDVI = lower UHI
        uhi_score = (pop / 20000.0) * (1.0 - ndvi)
        df.loc[idx, "uhi_score"] = round(uhi_score, 4)

    # Calendar features
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

    def get_season(row):
        m, lat = row["month"], row["latitude"]
        north = {
            12: 0,
            1: 0,
            2: 0,
            3: 1,
            4: 1,
            5: 1,
            6: 2,
            7: 2,
            8: 2,
            9: 3,
            10: 3,
            11: 3,
        }
        south = {
            12: 2,
            1: 2,
            2: 2,
            3: 3,
            4: 3,
            5: 3,
            6: 0,
            7: 0,
            8: 0,
            9: 1,
            10: 1,
            11: 1,
        }
        return north[m] if lat >= 0 else south[m]

    df["season"] = df.apply(get_season, axis=1)

    # ── 24-hour forecast target ────────────────────────────────────────
    # Shift heat_index forward by 1 day per city so the model learns
    # "given today's weather, what will tomorrow's heat index be?"
    # This converts the model from nowcasting → 24h forecasting.
    df["heat_index_tomorrow"] = np.nan
    for city in df["city"].unique():
        mask = df["city"] == city
        df.loc[mask, "heat_index_tomorrow"] = (
            df.loc[mask, "heat_index"].shift(-1).values
        )
    # Last day of each city has no tomorrow — these rows get dropped by dropna

    print(f"Feature engineering done: {df.shape[1]} total columns")
    return df


# ─────────────────────────────────────────────
# STEP 4: Scale and save
# ─────────────────────────────────────────────

FEATURE_COLS = [
    "temp_max",
    "temp_min",
    "temp_mean",
    "apparent_temp_max",
    "sunshine_hours",
    "precipitation_sum",
    "wind_speed_max",
    "heat_index",
    "humidity_est",
    "diurnal_range",
    "temp_anomaly",
    "temp_rolling_3d",
    "temp_rolling_7d",
    "temp_rolling_14d",
    "temp_rolling_30d",
    "hi_rolling_3d",
    "hi_rolling_7d",
    "heatwave_flag",
    "heatwave_streak",
    "pop_density",
    "ndvi",  # ← NEW: vegetation proxy
    "uhi_score",  # ← NEW: combined UHI intensity
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "season",
    "latitude",
    "longitude",
]

# ── Target is now tomorrow's heat index ───────────────────────────────────
TARGET_COL = "heat_index_tomorrow"


def build_heat_dataset():
    raw = load_raw_heat_data()
    with_hi = compute_heat_index(raw)
    featured = engineer_heat_features(with_hi)

    # Drop last day of each city (no tomorrow label) + any other NaNs
    featured = featured.dropna(subset=FEATURE_COLS + [TARGET_COL])

    X = featured[FEATURE_COLS].values
    y = featured[TARGET_COL].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, "models/heat_scaler.pkl")

    X_df = pd.DataFrame(X_scaled, columns=FEATURE_COLS)
    y_df = pd.Series(y, name=TARGET_COL)

    X_df.to_csv("data/processed/heat/X_heat.csv", index=False)
    y_df.to_csv("data/processed/heat/y_heat.csv", index=False)
    featured.to_csv("data/processed/heat/heat_featured.csv", index=False)

    print(
        f"\n✅ Heat dataset ready: "
        f"{X_df.shape[0]:,} samples × {X_df.shape[1]} features"
    )
    print(f"   Target: {TARGET_COL} (24h ahead forecast)")
    print(f"   Range: {y.min():.1f}°C – {y.max():.1f}°C | mean: {y.mean():.1f}°C")
    print(f"   New features: ndvi, uhi_score")
    return X_df, y_df


if __name__ == "__main__":
    build_heat_dataset()
