# backend/routers/heat.py

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from backend.schemas import HeatRequest, HeatResponse
from backend.model_loader import store

router = APIRouter(prefix="/heat", tags=["Urban Heat Monitoring"])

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
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "season",
    "latitude",
    "longitude",
]

STRESS_LABELS = {
    0: ("Normal", "#22c55e"),  # green
    1: ("Caution", "#eab308"),  # yellow
    2: ("Warning", "#f97316"),  # orange
    3: ("Danger", "#ef4444"),  # red
    4: ("Extreme Danger", "#7c3aed"),  # purple
}

RECOMMENDATIONS = {
    0: "No heat concerns. Normal outdoor activity is safe.",
    1: "Stay hydrated. Limit strenuous activity during peak afternoon hours.",
    2: "Avoid prolonged outdoor exposure 11am–4pm. Use fans or AC.",
    3: "Stay indoors with cooling. Risk of heat cramps and exhaustion is high.",
    4: "Extreme danger. Stay indoors, use AC, check on vulnerable individuals.",
}


def heat_index_to_stress(hi: float) -> int:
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


@router.post("/predict", response_model=HeatResponse)
def predict_heat(req: HeatRequest):
    if not store.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded yet")

    features = {col: getattr(req, col, 0.0) for col in FEATURE_COLS}
    X = pd.DataFrame([features])[FEATURE_COLS]
    X_scaled = store.heat_scaler.transform(X)

    predicted_hi = float(store.heat_model.predict(X_scaled)[0])
    stress_level = heat_index_to_stress(predicted_hi)
    label, color = STRESS_LABELS[stress_level]

    return HeatResponse(
        city=req.city,
        predicted_heat_index=round(predicted_hi, 2),
        stress_level=stress_level,
        stress_label=label,
        stress_color=color,
        is_heatwave=bool(req.heatwave_flag == 1),
        recommendation=RECOMMENDATIONS[stress_level],
    )


@router.get("/cities")
def get_heat_cities():
    return {
        "cities": [
            "Delhi",
            "Mumbai",
            "Dubai",
            "Singapore",
            "Bangkok",
            "Jakarta",
            "London",
            "Chennai",
        ]
    }
