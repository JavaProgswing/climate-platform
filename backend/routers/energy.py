# backend/routers/energy.py

import numpy as np
from fastapi import APIRouter, HTTPException
from backend.schemas import EnergyRequest, EnergyResponse
from backend.model_loader import store

router = APIRouter(prefix="/energy", tags=["Energy Forecasting"])

SEQUENCE_LENGTH = 48
N_FEATURES = 24

SUPPORTED_CITIES = ["london", "berlin", "paris"]


@router.post("/predict", response_model=EnergyResponse)
def predict_energy(req: EnergyRequest):
    if not store.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded yet")

    if store.energy_model is None:
        raise HTTPException(
            status_code=503,
            detail="Energy model unavailable — TensorFlow not installed",
        )

    city_key = req.city.lower()
    if city_key not in SUPPORTED_CITIES:
        raise HTTPException(
            status_code=400,
            detail=f"City '{req.city}' not supported. Choose from: {SUPPORTED_CITIES}",
        )

    # Validate sequence shape
    if len(req.sequence) != SEQUENCE_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"Sequence must have exactly {SEQUENCE_LENGTH} rows, got {len(req.sequence)}",
        )
    if any(len(row) != N_FEATURES for row in req.sequence):
        raise HTTPException(
            status_code=422, detail=f"Each row must have exactly {N_FEATURES} features"
        )

    # Scale features
    X = np.array(req.sequence, dtype=np.float32)  # (48, 24)
    X_flat = X.reshape(-1, N_FEATURES)
    X_scaled = store.energy_feat_scaler.transform(X_flat)
    X_seq = X_scaled.reshape(1, SEQUENCE_LENGTH, N_FEATURES)  # (1, 48, 24)

    # Predict (normalised 0–1)
    pred_norm = float(store.energy_model.predict(X_seq, verbose=0)[0][0])
    pred_norm = max(0.0, min(1.0, pred_norm))  # clip to valid range

    # Inverse scale to MW
    load_scaler = store.energy_load_scalers.get(city_key)
    if load_scaler:
        pred_mw = float(load_scaler.inverse_transform([[pred_norm]])[0][0])
    else:
        pred_mw = -1.0  # scaler missing — return normalised only

    return EnergyResponse(
        city=req.city,
        predicted_load_normalized=round(pred_norm, 4),
        predicted_load_mw=round(pred_mw, 1),
        forecast_horizon="next hour",
        confidence_note="BiLSTM trained on real OPSD grid data 2015–2019",
    )


@router.get("/cities")
def get_energy_cities():
    return {
        "cities": ["London", "Berlin", "Paris"],
        "note": "Energy forecasting uses real OPSD metered grid load data",
    }
