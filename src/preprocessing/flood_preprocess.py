# src/preprocessing/flood_preprocess.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os

os.makedirs("data/processed/flood", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ── Elevation dict (same as fetch script) ────────────────────────────────
# Kept here so preprocessing can add elevation even if the raw CSV
# was generated before elevation was added to the fetch script.
CITY_ELEVATIONS = {
    "Mumbai": 8,
    "Chennai": 6,
    "Delhi": 216,
    "Bangkok": 1,
    "Jakarta": 8,
    "Dubai": 5,
    "Singapore": 15,
    "London": 11,
}

# ─────────────────────────────────────────────
# STEP 1: Load raw data
# ─────────────────────────────────────────────


def load_raw_flood_data() -> pd.DataFrame:
    path = "data/raw/flood/all_cities_flood_weather.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Raw flood data not found at {path}\n"
            "Run: python src/data_ingestion/fetch_flood_data.py"
        )
    df = pd.read_csv(path, parse_dates=["timestamp"])

    # Add elevation if not already present (backwards compatibility)
    if "elevation" not in df.columns:
        print("  ℹ elevation column not found in raw data — adding from static dict")
        df["elevation"] = df["city"].map(CITY_ELEVATIONS).fillna(50.0)

    print(f"Loaded {len(df):,} hourly rows | Cities: {sorted(df['city'].unique())}")
    return df


# ─────────────────────────────────────────────
# STEP 2: Aggregate hourly → daily
#
# GFD labels are date-level not hour-level.
# We aggregate to daily so we can join directly
# against GFD event dates.
# ─────────────────────────────────────────────


def aggregate_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    df["date"] = df["timestamp"].dt.normalize()

    daily = (
        df.groupby(["city", "date", "latitude", "longitude", "elevation"])
        .agg(
            precipitation_sum=("precipitation_mm", "sum"),
            precipitation_max=("precipitation_mm", "max"),
            rain_sum=("rain_mm", "sum"),
            soil_moisture_mean=("soil_moisture_0_7", "mean"),
            soil_moisture_max=("soil_moisture_0_7", "max"),
            soil_moisture_deep=("soil_moisture_7_28", "mean"),
            evapotranspiration=("evapotranspiration", "sum"),
            surface_pressure=("surface_pressure", "mean"),
            wind_speed_max=("wind_speed", "max"),
            humidity_mean=("humidity", "mean"),
            temperature_mean=("temperature", "mean"),
            temperature_min=("temperature", "min"),
        )
        .reset_index()
    )

    # Clip soil moisture float noise
    daily["soil_moisture_mean"] = daily["soil_moisture_mean"].clip(lower=0)
    daily["soil_moisture_max"] = daily["soil_moisture_max"].clip(lower=0)
    daily["soil_moisture_deep"] = daily["soil_moisture_deep"].clip(lower=0)

    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values(["city", "date"]).reset_index(drop=True)
    print(f"Aggregated to {len(daily):,} daily rows")
    return daily


# ─────────────────────────────────────────────
# STEP 3: Label flood events using GFD
# ─────────────────────────────────────────────

CITY_COUNTRY_MAP = {
    "Mumbai": "India",
    "Chennai": "India",
    "Delhi": "India",
    "Bangkok": "Thailand",
    "Jakarta": "Indonesia",
    "Dubai": "UAE",
    "Singapore": "Singapore",
    "London": "United Kingdom",
}


def load_gfd_labels(path="data/raw/flood/GFD_Database.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(
            "\n❌ GFD database required — no synthetic fallback.\n"
            "   Run the download script:\n"
            "   python -c \"import requests,os; os.makedirs('data/raw/flood',exist_ok=True); "
            "open('data/raw/flood/GFD_Database.csv','wb').write(requests.get("
            "'https://raw.githubusercontent.com/cloudtostreet/MODIS_GlobalFloodDatabase"
            "/main/data/gfd_qcdatabase_2019_08_01.csv').content)\"\n"
        )

    gfd = pd.read_csv(path)
    gfd.columns = gfd.columns.str.strip().str.lower().str.replace(" ", "_")

    rename = {}
    for col in gfd.columns:
        cl = col.lower()
        if cl == "country":
            rename[col] = "country"
        elif cl in ("began", "start"):
            rename[col] = "start"
        elif cl in ("ended", "end"):
            rename[col] = "end"

    gfd = gfd.rename(columns=rename)
    gfd["start"] = pd.to_datetime(gfd["start"], errors="coerce")
    gfd["end"] = pd.to_datetime(gfd["end"], errors="coerce")
    gfd = gfd.dropna(subset=["start", "end", "country"])
    gfd = gfd[["country", "start", "end"]].copy()

    print(
        f"GFD loaded: {len(gfd):,} events | "
        f"{gfd['start'].min().year}–{gfd['end'].max().year}"
    )
    return gfd


def label_flood_events(daily: pd.DataFrame, gfd: pd.DataFrame) -> pd.DataFrame:
    daily = daily.copy()
    daily["flood_event"] = 0

    for city, country in CITY_COUNTRY_MAP.items():
        city_mask = daily["city"] == city
        country_gfd = gfd[gfd["country"].str.contains(country, case=False, na=False)]

        for _, event in country_gfd.iterrows():
            window_start = event["start"] - pd.Timedelta(days=2)
            flood_mask = (
                city_mask
                & (daily["date"] >= window_start)
                & (daily["date"] <= event["end"])
            )
            daily.loc[flood_mask, "flood_event"] = 1

    n_flood = daily["flood_event"].sum()
    n_total = len(daily)
    print(
        f"Labels: {n_flood:,} flood days | {n_total-n_flood:,} normal days "
        f"| ratio: {n_flood/n_total*100:.2f}%"
    )
    return daily


# ─────────────────────────────────────────────
# STEP 4: Feature Engineering
#
# Elevation is the key new feature here.
# Low elevation cities (Bangkok=1m, Jakarta=8m) flood at much
# lower rainfall thresholds than high elevation cities.
# The model can now learn elevation-conditioned thresholds.
#
# flood_risk_score combines elevation + water balance into
# a single composite risk signal:
#   - High precipitation + low elevation = extreme risk
#   - High precipitation + high elevation = lower risk
# ─────────────────────────────────────────────


def engineer_flood_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for city in df["city"].unique():
        mask = df["city"] == city
        city_df = df.loc[mask].copy().reset_index(drop=True)
        idx = df.index[mask]

        for window in [3, 7, 14, 30]:
            df.loc[idx, f"precip_rolling_{window}d"] = (
                city_df["precipitation_sum"]
                .rolling(window, min_periods=1)
                .sum()
                .round(6)
                .values
            )

        df.loc[idx, "precip_intensity_3d"] = (
            city_df["precipitation_max"].rolling(3, min_periods=1).max().values
        )

        soil_max = city_df["soil_moisture_max"].max()
        df.loc[idx, "soil_saturation_ratio"] = (
            (city_df["soil_moisture_max"] / soil_max).values if soil_max > 0 else 0
        )

        df.loc[idx, "antecedent_wetness"] = (
            city_df["soil_moisture_mean"].rolling(7, min_periods=1).mean().values
        )

        water_bal = city_df["precipitation_sum"] - city_df["evapotranspiration"]
        df.loc[idx, "water_balance"] = water_bal.values
        df.loc[idx, "water_balance_7d"] = (
            water_bal.rolling(7, min_periods=1).sum().values
        )

        # ── Elevation-adjusted flood risk score ──────────────────────────
        # Normalised to 0–1 scale:
        # score = (precip_7d / 500) × (1 - elevation / 500)
        # At sea level (elevation=0): score = precip_7d / 500
        # At 250m: score = precip_7d / 1000 (half the risk weight)
        # Capped at 1.0
        elev = city_df["elevation"].iloc[0]
        elev_factor = max(1.0 - elev / 500.0, 0.1)  # minimum 0.1 at very high elevation
        df.loc[idx, "elevation_risk_score"] = (
            (
                (city_df["precipitation_sum"].rolling(7, min_periods=1).sum() / 500.0)
                * elev_factor
            )
            .clip(0, 1)
            .values
        )

    # Calendar features
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)
    df["is_monsoon"] = df["month"].isin([6, 7, 8, 9]).astype(int)

    print(f"Feature engineering done: {df.shape[1]} total columns")
    return df


# ─────────────────────────────────────────────
# STEP 5: Scale, handle imbalance, save
#
# Class imbalance strategy: scale_pos_weight instead of SMOTE
#
# Why replace SMOTE with scale_pos_weight?
# SMOTE creates interpolated synthetic flood samples, which
# can introduce noise near decision boundaries. scale_pos_weight
# tells XGBoost to weight minority class errors more heavily
# during training — mathematically cleaner, no fabricated samples.
#
# We still save the imbalance ratio here so train_flood.py can
# compute scale_pos_weight automatically.
# ─────────────────────────────────────────────

FEATURE_COLS = [
    "precipitation_sum",
    "precipitation_max",
    "rain_sum",
    "soil_moisture_mean",
    "soil_moisture_max",
    "soil_moisture_deep",
    "evapotranspiration",
    "surface_pressure",
    "wind_speed_max",
    "humidity_mean",
    "temperature_mean",
    "temperature_min",
    "precip_rolling_3d",
    "precip_rolling_7d",
    "precip_rolling_14d",
    "precip_rolling_30d",
    "precip_intensity_3d",
    "soil_saturation_ratio",
    "antecedent_wetness",
    "water_balance",
    "water_balance_7d",
    "elevation",  # ← NEW
    "elevation_risk_score",  # ← NEW
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "is_monsoon",
    "latitude",
    "longitude",
]


def build_flood_dataset():
    raw = load_raw_flood_data()
    daily = aggregate_to_daily(raw)
    gfd = load_gfd_labels()
    labeled = label_flood_events(daily, gfd)
    featured = engineer_flood_features(labeled)
    featured = featured.dropna(subset=FEATURE_COLS)

    X = featured[FEATURE_COLS].values
    y = featured["flood_event"].values

    # ── Save raw (pre-balance) labels for scale_pos_weight calculation ──
    # train_flood.py reads this to compute the exact class ratio
    pd.Series(y, name="flood_event").to_csv(
        "data/processed/flood/y_flood_raw.csv", index=False
    )

    neg, pos = (y == 0).sum(), (y == 1).sum()
    print(
        f"Raw class ratio — neg:{neg:,} pos:{pos:,} "
        f"(scale_pos_weight = {neg/pos:.1f})"
    )

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, "models/flood_scaler.pkl")

    # Save — NO SMOTE here, class imbalance handled in training via scale_pos_weight
    X_df = pd.DataFrame(X_scaled, columns=FEATURE_COLS)
    y_df = pd.Series(y, name="flood_event")

    X_df.to_csv("data/processed/flood/X_flood.csv", index=False)
    y_df.to_csv("data/processed/flood/y_flood.csv", index=False)
    featured.to_csv("data/processed/flood/flood_featured.csv", index=False)

    print(
        f"\n✅ Flood dataset ready: "
        f"{X_df.shape[0]:,} samples × {X_df.shape[1]} features"
    )
    print(f"   Flood events: {y_df.sum():,} | Non-flood: {(y_df==0).sum():,}")
    print(f"   New features: elevation, elevation_risk_score")
    return X_df, y_df


if __name__ == "__main__":
    build_flood_dataset()
