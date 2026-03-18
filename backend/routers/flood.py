# backend/routers/flood.py

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Depends
from backend.schemas import FloodRequest, FloodResponse
from backend.model_loader import store

router = APIRouter(prefix="/flood", tags=["Flood Prediction"])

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
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "is_monsoon",
    "latitude",
    "longitude",
]


def probability_to_risk_level(prob: float) -> str:
    if prob < 0.25:
        return "Low"
    elif prob < 0.50:
        return "Moderate"
    elif prob < 0.75:
        return "High"
    else:
        return "Extreme"


@router.post("/predict", response_model=FloodResponse)
def predict_flood(req: FloodRequest):
    if not store.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded yet")

    # Build feature vector in exact training order
    features = {col: getattr(req, col, 0.0) for col in FEATURE_COLS}
    X = pd.DataFrame([features])[FEATURE_COLS]

    # Scale
    X_scaled = store.flood_scaler.transform(X)

    # Predict probability
    prob = float(store.flood_model.predict_proba(X_scaled)[0][1])
    flood_risk = prob >= store.flood_threshold

    # Top drivers from feature importance × input magnitude
    importances = store.flood_model.feature_importances_
    feature_names = FEATURE_COLS
    raw_values = X.values[0]
    # Weight importance by absolute feature value (scaled)
    driver_scores = {
        feature_names[i]: round(float(importances[i] * abs(X_scaled[0][i])), 4)
        for i in range(len(feature_names))
    }
    top_drivers = dict(
        sorted(driver_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    )

    return FloodResponse(
        city=req.city,
        flood_probability=round(prob, 4),
        flood_risk=flood_risk,
        risk_level=probability_to_risk_level(prob),
        threshold_used=round(store.flood_threshold, 3),
        top_drivers=top_drivers,
    )


@router.get("/cities")
def get_flood_cities():
    """Returns cities supported by the flood model."""
    return {
        "cities": [
            "Mumbai",
            "Chennai",
            "Delhi",
            "Bangkok",
            "Jakarta",
            "Dubai",
            "Singapore",
            "London",
        ]
    }
