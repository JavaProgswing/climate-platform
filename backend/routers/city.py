# backend/routers/city.py
#
# Two endpoints:
#   GET /city/search?q=Bangkok     → geocoding, returns candidates
#   POST /city/analyse             → takes lat/lon, fetches live weather,
#                                    builds all 3 feature vectors, returns them
#
# This means the frontend just sends a city name → gets back
# ready-to-use feature vectors for all 3 models.

import httpx
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

router = APIRouter(prefix="/city", tags=["City Search"])


# ─────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────


class CityCandidate(BaseModel):
    name: str
    country: str
    admin1: str | None  # state/province
    latitude: float
    longitude: float
    population: int | None


class AnalyseRequest(BaseModel):
    name: str
    latitude: float
    longitude: float
    population: int | None = None


# ─────────────────────────────────────────────
# Geocoding — Open-Meteo (free, no key)
# ─────────────────────────────────────────────


@router.get("/search", response_model=list[CityCandidate])
async def search_city(q: str = Query(..., min_length=2)):
    """
    Geocode a city name using Open-Meteo's free geocoding API.
    Returns up to 8 candidates with coordinates.
    """
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": q, "count": 8, "language": "en", "format": "json"}

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(url, params=params)

    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail="Geocoding API unavailable")

    data = resp.json()
    results = data.get("results", [])

    return [
        CityCandidate(
            name=r.get("name", ""),
            country=r.get("country", ""),
            admin1=r.get("admin1"),
            latitude=r["latitude"],
            longitude=r["longitude"],
            population=r.get("population"),
        )
        for r in results
    ]


# ─────────────────────────────────────────────
# Live weather fetch + feature builder
# ─────────────────────────────────────────────


async def fetch_live_weather(lat: float, lon: float) -> dict:
    """
    Fetches last 30 days of daily weather + current conditions
    from Open-Meteo. This gives us enough history to compute
    rolling precipitation windows (3d, 7d, 14d, 30d).
    """
    url = "https://archive-api.open-meteo.com/v1/archive"

    # Use yesterday as end date (archive API has 1-day lag)
    from datetime import date, timedelta

    end = (date.today() - timedelta(days=1)).isoformat()
    start = (date.today() - timedelta(days=31)).isoformat()

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": [
            "precipitation_sum",
            "rain_sum",
            "precipitation_hours",
            "temperature_2m_max",
            "temperature_2m_min",
            "temperature_2m_mean",
            "apparent_temperature_max",
            "wind_speed_10m_max",
            "sunshine_duration",
            "et0_fao_evapotranspiration",
            "surface_pressure_mean",
            "relative_humidity_2m_mean",
            "soil_moisture_0_to_7cm_mean",
        ],
        "timezone": "auto",
    }

    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.get(url, params=params)

    if resp.status_code != 200:
        raise HTTPException(
            status_code=502, detail=f"Open-Meteo weather API error: {resp.text[:200]}"
        )

    return resp.json()


def build_flood_features(weather: dict, lat: float, lon: float) -> dict:
    """
    Build the flood feature vector from 30 days of daily weather data.
    Rolling windows computed from actual historical data — not estimates.
    """
    d = weather["daily"]
    n = len(d["precipitation_sum"])
    if n < 7:
        raise HTTPException(status_code=422, detail="Insufficient weather history")

    precip = np.array(d["precipitation_sum"], dtype=float)
    rain = np.array(d["rain_sum"], dtype=float)
    soil = np.array(d["soil_moisture_0_to_7cm_mean"], dtype=float)
    et = np.array(d["et0_fao_evapotranspiration"], dtype=float)
    press = np.array(d["surface_pressure_mean"], dtype=float)
    wind = np.array(d["wind_speed_10m_max"], dtype=float)
    hum = np.array(d["relative_humidity_2m_mean"], dtype=float)
    tMean = np.array(d["temperature_2m_mean"], dtype=float)
    tMin = np.array(d["temperature_2m_min"], dtype=float)

    # Use most recent day as the "today" feature
    # Rolling windows look back from today
    def safe(arr, i=-1):
        v = float(arr[i]) if not np.isnan(arr[i]) else float(np.nanmean(arr))
        return round(v, 4)

    def roll_sum(arr, w):
        return round(float(np.nansum(arr[-w:])), 4)

    def roll_mean(arr, w):
        return round(float(np.nanmean(arr[-w:])), 4)

    soil_max_val = float(np.nanmax(soil)) or 1.0
    soil_clip = np.clip(soil, 0, None)

    # Calendar encoding
    month = datetime.now(timezone.utc).month
    doy = datetime.now(timezone.utc).timetuple().tm_yday
    month_sin = round(np.sin(2 * np.pi * month / 12), 4)
    month_cos = round(np.cos(2 * np.pi * month / 12), 4)
    doy_sin = round(np.sin(2 * np.pi * doy / 365), 4)
    doy_cos = round(np.cos(2 * np.pi * doy / 365), 4)
    is_monsoon = 1 if month in [6, 7, 8, 9] else 0

    water_bal = precip - et
    today_precip_max = safe(precip)  # daily total as proxy for max hourly

    return {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "precipitation_sum": safe(precip),
        "precipitation_max": today_precip_max,
        "rain_sum": safe(rain),
        "soil_moisture_mean": round(float(np.nanmean(soil_clip[-7:])), 4),
        "soil_moisture_max": round(float(np.nanmax(soil_clip[-3:])), 4),
        "soil_moisture_deep": round(float(np.nanmean(soil_clip[-14:])), 4),
        "evapotranspiration": safe(et),
        "surface_pressure": safe(press),
        "wind_speed_max": safe(wind),
        "humidity_mean": safe(hum),
        "temperature_mean": safe(tMean),
        "temperature_min": safe(tMin),
        "precip_rolling_3d": roll_sum(precip, 3),
        "precip_rolling_7d": roll_sum(precip, 7),
        "precip_rolling_14d": roll_sum(precip, 14),
        "precip_rolling_30d": roll_sum(precip, min(30, n)),
        "precip_intensity_3d": round(float(np.nanmax(precip[-3:])), 4),
        "soil_saturation_ratio": round(
            float(np.nanmax(soil_clip[-3:])) / soil_max_val, 4
        ),
        "antecedent_wetness": roll_mean(soil_clip, 7),
        "water_balance": round(float(water_bal[-1]), 4),
        "water_balance_7d": round(float(np.nansum(water_bal[-7:])), 4),
        "month_sin": month_sin,
        "month_cos": month_cos,
        "doy_sin": doy_sin,
        "doy_cos": doy_cos,
        "is_monsoon": is_monsoon,
    }


def build_heat_features(
    weather: dict, lat: float, lon: float, pop_density: int = 1000
) -> dict:
    """
    Build heat feature vector from 30 days of daily weather.
    Heat index computed from temp + humidity using NOAA Rothfusz.
    """
    d = weather["daily"]
    tMax = np.array(d["temperature_2m_max"], dtype=float)
    tMin = np.array(d["temperature_2m_min"], dtype=float)
    tMean = np.array(d["temperature_2m_mean"], dtype=float)
    tApp = np.array(d["apparent_temperature_max"], dtype=float)
    wind = np.array(d["wind_speed_10m_max"], dtype=float)
    sun = np.array(d["sunshine_duration"], dtype=float)
    precip = np.array(d["precipitation_sum"], dtype=float)
    hum = np.array(d["relative_humidity_2m_mean"], dtype=float)

    def safe(arr, i=-1):
        v = float(arr[i]) if not np.isnan(arr[i]) else float(np.nanmean(arr))
        return round(v, 4)

    def roll_mean(arr, w):
        return round(float(np.nanmean(arr[-w:])), 4)

    T = safe(tMax)
    RH = safe(hum)

    # NOAA Rothfusz heat index
    if T > 27:
        HI = (
            -8.78469
            + 1.61139 * T
            + 2.33855 * RH
            - 0.14612 * T * RH
            - 0.01231 * T**2
            - 0.01642 * RH**2
            + 0.00221 * T**2 * RH
            + 0.000725 * T * RH**2
            - 0.000004 * T**2 * RH**2
        )
    else:
        HI = T
    HI = round(HI, 2)

    # Rolling heat index approximation
    hi_series = np.where(tMax > 27, -8.78469 + 1.61139 * tMax + 2.33855 * hum, tMax)

    # Heatwave: 3+ consecutive days above 35°C
    above35 = (tMax > 35).astype(int)
    streak = 0
    for v in above35:
        streak = streak + 1 if v else 0
    hw_flag = 1 if streak >= 3 else 0
    hw_streak = int(streak)

    # Temperature anomaly vs 30d mean
    baseline = float(np.nanmean(tMean))
    anomaly = round(float(tMean[-1]) - baseline, 3)

    month = datetime.now(timezone.utc).month
    doy = datetime.now(timezone.utc).timetuple().tm_yday
    season_map = {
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
    season = (
        season_map[month] if lat >= 0 else {0: 2, 1: 3, 2: 0, 3: 1}[season_map[month]]
    )

    return {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "pop_density": pop_density,
        "temp_max": T,
        "temp_min": safe(tMin),
        "temp_mean": safe(tMean),
        "apparent_temp_max": safe(tApp),
        "sunshine_hours": round(safe(sun) / 3600, 2),
        "precipitation_sum": safe(precip),
        "wind_speed_max": safe(wind),
        "heat_index": HI,
        "humidity_est": RH,
        "diurnal_range": round(T - safe(tMin), 3),
        "temp_anomaly": anomaly,
        "temp_rolling_3d": roll_mean(tMean, 3),
        "temp_rolling_7d": roll_mean(tMean, 7),
        "temp_rolling_14d": roll_mean(tMean, 14),
        "temp_rolling_30d": roll_mean(tMean, min(30, len(tMean))),
        "hi_rolling_3d": roll_mean(hi_series, 3),
        "hi_rolling_7d": roll_mean(hi_series, 7),
        "heatwave_flag": hw_flag,
        "heatwave_streak": hw_streak,
        "month_sin": round(np.sin(2 * np.pi * month / 12), 4),
        "month_cos": round(np.cos(2 * np.pi * month / 12), 4),
        "doy_sin": round(np.sin(2 * np.pi * doy / 365), 4),
        "doy_cos": round(np.cos(2 * np.pi * doy / 365), 4),
        "season": season,
    }


@router.post("/analyse")
async def analyse_city(req: AnalyseRequest):
    """
    Given a city name + coordinates:
    1. Fetches 30 days of real historical weather from Open-Meteo
    2. Builds feature vectors for flood + heat models
    3. Returns them ready for the prediction endpoints

    The frontend can then call /flood/predict and /heat/predict
    directly with these feature vectors.
    """
    weather = await fetch_live_weather(req.latitude, req.longitude)

    flood_features = build_flood_features(weather, req.latitude, req.longitude)
    heat_features = build_heat_features(
        weather, req.latitude, req.longitude, pop_density=req.population or 1000
    )

    # Nearest energy city (for proxy)
    ENERGY_LOCS = {
        "London": (51.51, -0.13),
        "Berlin": (52.52, 13.41),
        "Paris": (48.85, 2.35),
    }
    nearest = min(
        ENERGY_LOCS,
        key=lambda c: (req.latitude - ENERGY_LOCS[c][0]) ** 2
        + (req.longitude - ENERGY_LOCS[c][1]) ** 2,
    )

    return {
        "city": req.name,
        "latitude": req.latitude,
        "longitude": req.longitude,
        "flood_features": flood_features,
        "heat_features": heat_features,
        "energy_proxy": nearest,
        "weather_period": f"{weather['daily']['time'][0]} → {weather['daily']['time'][-1]}",
    }
