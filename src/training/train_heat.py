# src/training/train_heat.py
#
# Model: LightGBM Regressor
#
# Key changes from previous version:
#   1. Target is now heat_index_tomorrow (24h ahead)
#      The model now answers "given today's conditions,
#      what will tomorrow's heat stress be?" — actionable
#      for issuing next-day heat alerts.
#
#   2. ndvi and uhi_score added as features
#      Vegetation cover (NDVI) and combined UHI intensity
#      help the model understand city-specific heat amplification.
#
#   3. Alert level accuracy now measures next-day prediction
#      We report how often the model correctly predicts
#      tomorrow's alert level from today's data.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
import joblib
import json
import os

os.makedirs("models", exist_ok=True)

TARGET_COL = "heat_index_tomorrow"


def load_heat_data():
    X = pd.read_csv("data/processed/heat/X_heat.csv")
    y = pd.read_csv("data/processed/heat/y_heat.csv").squeeze()
    print(f"Loaded: X={X.shape}, y={y.shape}")
    print(
        f"Target ({TARGET_COL}): "
        f"min={y.min():.1f}  mean={y.mean():.1f}  max={y.max():.1f}"
    )
    return X, y


def heat_index_to_stress_level(hi: float) -> int:
    if hi < 27:
        return 0
    elif hi < 32:
        return 1
    elif hi < 39:
        return 2
    elif hi < 51:
        return 3
    else:
        return 4


def train_heat_model(X: pd.DataFrame, y: pd.Series):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train: {X_train.shape[0]:,} | Val: {X_val.shape[0]:,}")

    model = lgb.LGBMRegressor(
        n_estimators=1000,
        max_depth=8,
        learning_rate=0.03,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.05,
        reg_lambda=0.5,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    callbacks = [
        lgb.early_stopping(stopping_rounds=50, verbose=True),
        lgb.log_evaluation(period=100),
    ]

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=callbacks,
    )

    y_pred = model.predict(X_val)

    mae = mean_absolute_error(y_val, y_pred)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2 = r2_score(y_val, y_pred)

    print(f"\n── Validation Metrics (24h ahead forecast) ────────")
    print(f"MAE:  {mae:.3f}°C   ← average error predicting tomorrow's heat index")
    print(f"RMSE: {rmse:.3f}°C")
    print(f"R²:   {r2:.4f}")

    # Alert level accuracy — how often does predicted tomorrow match actual tomorrow
    stress_fn = np.vectorize(heat_index_to_stress_level)
    actual_levels = stress_fn(y_val.values)
    predicted_levels = stress_fn(y_pred)
    level_accuracy = (actual_levels == predicted_levels).mean()

    print(f"\nNext-day alert level accuracy: {level_accuracy*100:.1f}%")
    print("(% of days where predicted tomorrow's alert level matches actual)")

    print("\nPer-level breakdown:")
    level_names = {0: "Normal", 1: "Caution", 2: "Warning", 3: "Danger", 4: "Extreme"}
    for level in range(5):
        mask = actual_levels == level
        if mask.sum() > 0:
            acc = (predicted_levels[mask] == level).mean()
            print(
                f"  Level {level} ({level_names[level]}): "
                f"{mask.sum():,} samples, accuracy={acc*100:.1f}%"
            )

    importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(
        ascending=False
    )

    print(f"\nTop 10 features:")
    print(importance.head(10).round(1).to_string())

    # Check how new features rank
    for f in ["ndvi", "uhi_score"]:
        if f in importance:
            rank = importance.index.get_loc(f) + 1
            print(f"\n  {f} importance rank: #{rank} of {len(importance)}")

    return (
        model,
        importance,
        {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "level_accuracy": level_accuracy,
        },
    )


def save_heat_model(model, importance: pd.Series, metrics: dict):
    joblib.dump(model, "models/heat_model.pkl")

    metadata = {
        "model_type": "LGBMRegressor",
        "target": TARGET_COL,
        "forecast_type": "24h ahead — predicts tomorrow from today",
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "top_features": importance.head(10).index.tolist(),
        "feature_importance": importance.round(2).to_dict(),
        "new_features": ["ndvi", "uhi_score"],
        "stress_level_thresholds": {
            "0_normal": "HI < 27°C",
            "1_caution": "27 ≤ HI < 32°C",
            "2_warning": "32 ≤ HI < 39°C",
            "3_danger": "39 ≤ HI < 51°C",
            "4_extreme": "HI ≥ 51°C",
        },
    }
    with open("models/heat_model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n✅ Heat model saved:")
    print("   models/heat_model.pkl")
    print("   models/heat_model_metadata.json")
    print(f"   Target: {TARGET_COL}")


def run_cross_validation(X: pd.DataFrame, y: pd.Series):
    print("\n── Cross-Validation (5-fold) ───────────────────────")
    model = lgb.LGBMRegressor(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.03,
        num_leaves=63,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    mae_scores = cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error")
    r2_scores = cross_val_score(model, X, y, cv=cv, scoring="r2")

    print(f"MAE per fold:  {(-mae_scores).round(3)}")
    print(f"Mean MAE:      {(-mae_scores).mean():.3f}°C ± {mae_scores.std():.3f}")
    print(f"R² per fold:   {r2_scores.round(4)}")
    print(f"Mean R²:       {r2_scores.mean():.4f} ± {r2_scores.std():.4f}")


if __name__ == "__main__":
    X, y = load_heat_data()
    model, importance, metrics = train_heat_model(X, y)
    save_heat_model(model, importance, metrics)
    run_cross_validation(X, y)
