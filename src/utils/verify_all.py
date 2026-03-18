# src/utils/verify_all.py

import pandas as pd
import numpy as np
import os

DIVIDER = "=" * 60


def section(title):
    print(f"\n{DIVIDER}\n  {title}\n{DIVIDER}")


def check_nulls(df, name):
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0]
    if nulls.empty:
        print(f"  ✅ No nulls in {name}")
    else:
        print(f"  ❌ Nulls in {name}:")
        for col, n in nulls.items():
            print(f"     {col}: {n:,} ({n/len(df)*100:.2f}%)")


def check_duplicates(df, name):
    d = df.duplicated().sum()
    print(f"  {'✅' if d==0 else '❌'} Duplicates in {name}: {d:,}")


def check_inf(df, name):
    numeric = df.select_dtypes(include=[np.number])
    inf_cols = numeric.columns[np.isinf(numeric).any()].tolist()
    print(
        f"  {'✅' if not inf_cols else '❌'} Inf values in {name}: "
        f"{'none' if not inf_cols else inf_cols}"
    )


def check_feature_scale(df, name):
    numeric = df.select_dtypes(include=[np.number])
    bad = [
        (c, round(numeric[c].mean(), 3), round(numeric[c].std(), 3))
        for c in numeric.columns
        if abs(numeric[c].mean()) > 0.5 or abs(numeric[c].std() - 1.0) > 0.5
    ]
    if not bad:
        print(f"  ✅ Feature scaling correct in {name}")
    else:
        print(f"  ⚠️  Scaling anomalies in {name} (expect mean≈0, std≈1):")
        for col, m, s in bad:
            print(f"     {col}: mean={m}, std={s}")


def check_value_range(series, name, lo, hi):
    out = ((series < lo) | (series > hi)).sum()
    if out == 0:
        print(f"  ✅ {name} within [{lo}, {hi}]")
    else:
        print(
            f"  ⚠️  {name}: {out:,} outside [{lo},{hi}] "
            f"(min={series.min():.2f}, max={series.max():.2f})"
        )


def check_class_balance(y, name):
    counts = y.value_counts()
    ratio = counts.min() / counts.max()
    print(f"\n  Class distribution ({name}):")
    for cls, n in counts.items():
        print(f"     class {cls}: {n:,} ({n/len(y)*100:.1f}%)")
    if ratio < 0.1:
        print(
            f"  ⚠️  Severely imbalanced (ratio={ratio:.3f}) "
            f"— handled by scale_pos_weight in training"
        )
    else:
        print(f"  ✅ Class balance ratio={ratio:.3f}")


def check_temporal_continuity(df, date_col, city_col, freq, name):
    gaps = False
    for city in df[city_col].unique():
        city_df = df[df[city_col] == city].sort_values(date_col)
        expected = pd.date_range(
            city_df[date_col].min(), city_df[date_col].max(), freq=freq
        )
        n_gaps = len(expected) - len(city_df)
        if n_gaps > 0:
            print(f"  ⚠️  {name} | {city}: {n_gaps:,} missing {freq} periods")
            gaps = True
    if not gaps:
        print(f"  ✅ No temporal gaps in {name}")


# ─────────────────────────────────────────────
def verify_flood():
    section("FLOOD DATASET")

    paths = {
        "X": "data/processed/flood/X_flood.csv",
        "y": "data/processed/flood/y_flood.csv",
        "f": "data/processed/flood/flood_featured.csv",
        "raw_y": "data/processed/flood/y_flood_raw.csv",
    }

    if not all(os.path.exists(p) for p in [paths["X"], paths["y"], paths["f"]]):
        print("  ❌ Files missing — run flood_preprocess.py")
        return

    X = pd.read_csv(paths["X"])
    y = pd.read_csv(paths["y"]).squeeze()
    featured = pd.read_csv(paths["f"], parse_dates=["date"])

    print(f"\n  Shape: X={X.shape}, y={y.shape}")

    check_nulls(X, "X_flood")
    check_inf(X, "X_flood")
    check_duplicates(X, "X_flood")
    check_feature_scale(X, "X_flood")
    check_class_balance(y, "flood_event")

    # Check scale_pos_weight source
    if os.path.exists(paths["raw_y"]):
        raw_y = pd.read_csv(paths["raw_y"]).squeeze()
        neg, pos = (raw_y == 0).sum(), (raw_y == 1).sum()
        print(f"\n  ✅ Raw labels found — scale_pos_weight = {neg/pos:.1f}")
    else:
        print(f"  ⚠️  y_flood_raw.csv not found — re-run flood_preprocess.py")

    # New feature checks
    print("\n  New feature checks:")
    if "elevation" in featured.columns:
        check_value_range(featured["elevation"], "elevation (m)", 0, 5000)
        print(
            f"     Elevation values: {featured.groupby('city')['elevation'].first().to_dict()}"
        )
    else:
        print("  ⚠️  elevation column missing — re-run fetch + preprocess")

    if "elevation_risk_score" in featured.columns:
        check_value_range(
            featured["elevation_risk_score"], "elevation_risk_score", 0, 1
        )
    else:
        print("  ⚠️  elevation_risk_score missing")

    print("\n  Domain checks:")
    check_value_range(featured["precipitation_sum"], "precipitation (mm)", 0, 800)
    check_value_range(featured["soil_moisture_mean"], "soil moisture (m³/m³)", 0, 0.65)
    check_value_range(featured["humidity_mean"], "humidity (%)", 0, 100)
    check_value_range(featured["temperature_mean"], "temperature (°C)", -20, 55)

    check_temporal_continuity(featured, "date", "city", "D", "flood")

    if (
        "precip_rolling_30d" in featured.columns
        and "precip_rolling_7d" in featured.columns
    ):
        violations = (
            featured["precip_rolling_30d"] < featured["precip_rolling_7d"] - 1e-4
        ).sum()
        print(
            f"  {'✅' if violations==0 else '❌'} Rolling window ordering (30d >= 7d): "
            f"{violations} violations"
        )


# ─────────────────────────────────────────────
def verify_heat():
    section("HEAT DATASET")

    paths = {
        "X": "data/processed/heat/X_heat.csv",
        "y": "data/processed/heat/y_heat.csv",
        "f": "data/processed/heat/heat_featured.csv",
    }

    if not all(os.path.exists(p) for p in paths.values()):
        print("  ❌ Files missing — run heat_preprocess.py")
        return

    X = pd.read_csv(paths["X"])
    y = pd.read_csv(paths["y"]).squeeze()
    featured = pd.read_csv(paths["f"], parse_dates=["date"])

    print(f"\n  Shape: X={X.shape}, y={y.shape}")

    check_nulls(X, "X_heat")
    check_inf(X, "X_heat")
    check_duplicates(X, "X_heat")
    check_feature_scale(X, "X_heat")

    # Detect forecast target
    target_col = y.name if hasattr(y, "name") else "unknown"
    is_tomorrow = "tomorrow" in str(target_col)
    print(f"\n  Target column: {target_col}")
    print(
        f"  Forecast type: {'✅ 24h ahead' if is_tomorrow else '⚠️ nowcast (run updated preprocess)'}"
    )

    print(f"\n  Target stats:")
    print(
        f"     min={y.min():.1f}°C | mean={y.mean():.1f}°C | "
        f"max={y.max():.1f}°C | std={y.std():.2f}"
    )

    if "heat_stress_level" in featured.columns:
        print(f"\n  Heat stress level distribution (today's actual):")
        labels = {0: "Normal", 1: "Caution", 2: "Warning", 3: "Danger", 4: "Extreme"}
        for lv, nm in labels.items():
            n = (featured["heat_stress_level"] == lv).sum()
            print(f"     {lv} ({nm}): {n:,} ({n/len(featured)*100:.1f}%)")

    # New feature checks
    print("\n  New feature checks:")
    if "ndvi" in featured.columns:
        check_value_range(featured["ndvi"], "NDVI", 0, 1)
        print(
            f"     NDVI per city: {featured.groupby('city')['ndvi'].first().round(2).to_dict()}"
        )
    else:
        print("  ⚠️  ndvi column missing — run updated heat_preprocess.py")

    if "uhi_score" in featured.columns:
        check_value_range(featured["uhi_score"], "UHI score", 0, 1)
    else:
        print("  ⚠️  uhi_score missing")

    print("\n  Domain checks:")
    check_value_range(featured["temp_max"], "temp_max (°C)", -20, 60)
    check_value_range(featured["temp_min"], "temp_min (°C)", -30, 50)
    check_value_range(featured["heat_index"], "heat_index (°C)", -10, 82)
    check_value_range(featured["humidity_est"], "humidity_est (%)", 0, 100)
    check_value_range(featured["sunshine_hours"], "sunshine_hours", 0, 24)

    check_temporal_continuity(featured, "date", "city", "D", "heat")

    if "heatwave_flag" in featured.columns and "heatwave_streak" in featured.columns:
        bad = (
            (featured["heatwave_flag"] == 1) & (featured["heatwave_streak"] < 3)
        ).sum()
        print(f"  {'✅' if bad==0 else '❌'} Heatwave flag consistent with streak >= 3")


# ─────────────────────────────────────────────
def verify_energy():
    section("ENERGY DATASET")

    x_path = "data/processed/energy/X_energy.npy"
    y_path = "data/processed/energy/y_energy.npy"

    if not all(os.path.exists(p) for p in [x_path, y_path]):
        print("  ❌ Files missing — run energy_preprocess.py")
        return

    X = np.load(x_path)
    y = np.load(y_path)

    print(f"\n  X shape: {X.shape}  (samples × timesteps × features)")
    print(f"  y shape: {y.shape}")

    print(
        f"  {'✅' if not np.isnan(X).any() else '❌'} NaN in X_energy: "
        f"{np.isnan(X).sum():,}"
    )
    print(
        f"  {'✅' if not np.isinf(X).any() else '❌'} Inf in X_energy: "
        f"{np.isinf(X).sum():,}"
    )

    X_flat = X.reshape(-1, X.shape[2])
    means = X_flat.mean(axis=0)
    stds = X_flat.std(axis=0)
    bad_m = (np.abs(means) > 0.5).sum()
    bad_s = (np.abs(stds - 1.0) > 0.5).sum()
    print(
        f"  {'✅' if bad_m==0 and bad_s==0 else '⚠️'} Feature scaling: "
        f"{bad_m} mean issues, {bad_s} std issues"
    )

    print(f"\n  Target (energy_load_mw) stats:")
    print(
        f"     min={y.min():.4f} | mean={y.mean():.4f} | "
        f"max={y.max():.4f} | std={y.std():.4f}"
    )
    ok = y.min() >= -0.01 and y.max() <= 1.01
    print(f"  {'✅' if ok else '❌'} Target in [0, 1]")
    print(f"  {'✅' if X.shape[1]==48 else '❌'} Sequence length = 48h")

    scalers = [
        "models/energy_feature_scaler.pkl",
        "models/energy_load_scaler_london.pkl",
        "models/energy_load_scaler_berlin.pkl",
        "models/energy_load_scaler_paris.pkl",
    ]
    for s in scalers:
        print(f"  {'✅' if os.path.exists(s) else '❌'} {s}")


# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🔍 CLIMATE PLATFORM — DATA VERIFICATION REPORT")
    verify_flood()
    verify_heat()
    verify_energy()
    print(f"\n{DIVIDER}\n  Verification complete.\n{DIVIDER}")
