# backend/schemas.py
#
# Pydantic models for all request and response bodies.
# These validate inputs automatically — FastAPI returns
# a clear 422 error if required fields are missing or wrong type.

from pydantic import BaseModel, Field
from typing import Optional
from enum import IntEnum


# ─────────────────────────────────────────────
# Shared
# ─────────────────────────────────────────────


class CityInfo(BaseModel):
    name: str
    latitude: float
    longitude: float


# ─────────────────────────────────────────────
# Flood
# ─────────────────────────────────────────────


class FloodRequest(BaseModel):
    city: str
    latitude: float
    longitude: float
    precipitation_sum: float = Field(..., ge=0, description="mm")
    precipitation_max: float = Field(..., ge=0, description="mm")
    rain_sum: float = Field(..., ge=0)
    soil_moisture_mean: float = Field(..., ge=0)
    soil_moisture_max: float = Field(..., ge=0)
    soil_moisture_deep: float = Field(..., ge=0)
    evapotranspiration: float
    surface_pressure: float
    wind_speed_max: float = Field(..., ge=0)
    humidity_mean: float = Field(..., ge=0, le=100)
    temperature_mean: float
    temperature_min: float
    precip_rolling_3d: float = Field(..., ge=0)
    precip_rolling_7d: float = Field(..., ge=0)
    precip_rolling_14d: float = Field(..., ge=0)
    precip_rolling_30d: float = Field(..., ge=0)
    precip_intensity_3d: float = Field(..., ge=0)
    soil_saturation_ratio: float = Field(..., ge=0, le=1)
    antecedent_wetness: float = Field(..., ge=0)
    water_balance: float
    water_balance_7d: float
    month_sin: float
    month_cos: float
    doy_sin: float
    doy_cos: float
    is_monsoon: int = Field(..., ge=0, le=1)


class FloodResponse(BaseModel):
    city: str
    flood_probability: float = Field(..., description="0–1 probability")
    flood_risk: bool = Field(..., description="True if above threshold")
    risk_level: str = Field(..., description="Low/Moderate/High/Extreme")
    threshold_used: float
    top_drivers: dict = Field(..., description="Top contributing features")


# ─────────────────────────────────────────────
# Heat
# ─────────────────────────────────────────────


class HeatRequest(BaseModel):
    city: str
    latitude: float
    longitude: float
    pop_density: float = Field(..., ge=0)
    temp_max: float
    temp_min: float
    temp_mean: float
    apparent_temp_max: float
    sunshine_hours: float = Field(..., ge=0, le=24)
    precipitation_sum: float = Field(..., ge=0)
    wind_speed_max: float = Field(..., ge=0)
    heat_index: float
    humidity_est: float = Field(..., ge=0, le=100)
    diurnal_range: float
    temp_anomaly: float
    temp_rolling_3d: float
    temp_rolling_7d: float
    temp_rolling_14d: float
    temp_rolling_30d: float
    hi_rolling_3d: float
    hi_rolling_7d: float
    heatwave_flag: int = Field(..., ge=0, le=1)
    heatwave_streak: int = Field(..., ge=0)
    month_sin: float
    month_cos: float
    doy_sin: float
    doy_cos: float
    season: int = Field(..., ge=0, le=3)


class HeatResponse(BaseModel):
    city: str
    predicted_heat_index: float = Field(..., description="°C")
    stress_level: int = Field(..., description="0–4")
    stress_label: str
    stress_color: str = Field(..., description="hex color for UI")
    is_heatwave: bool
    recommendation: str


# ─────────────────────────────────────────────
# Energy
# ─────────────────────────────────────────────


class EnergyRequest(BaseModel):
    city: str = Field(..., description="London, Berlin or Paris")
    # 48-hour sequence of weather + time features
    # Each item in the list is one hour's feature vector
    sequence: list[list[float]] = Field(
        ..., description="48 rows × 24 features — hourly data for past 48 hours"
    )


class EnergyResponse(BaseModel):
    city: str
    predicted_load_normalized: float = Field(..., description="0–1 scale")
    predicted_load_mw: float = Field(..., description="MW")
    forecast_horizon: str = Field(..., description="next hour")
    confidence_note: str


# ─────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    available_endpoints: list[str]
