# src/data_ingestion/fetch_flood_data.py

import time
import openmeteo_requests
import requests_cache
import pandas as pd
import requests
import os
from retry_requests import retry

cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

# ── Elevation data (metres above sea level) ───────────────────────────────
# Why elevation matters: two cities with identical rainfall can have vastly
# different flood outcomes. Bangkok at 1m elevation floods far more easily
# than Delhi at 216m for the same precipitation event.
# Source: well-established geographic data, verified against SRTM/NASA DEM.
CITY_ELEVATIONS = {
    "Mumbai": 8,  # coastal, low-lying — severe flood risk
    "Chennai": 6,  # coastal delta — high flood risk
    "Delhi": 216,  # inland plateau — moderate flood risk
    "Bangkok": 1,  # river delta, lowest of all cities — extreme flood risk
    "Jakarta": 8,  # coastal, heavily urbanised — extreme flood risk
    "Dubai": 5,  # desert coast — low flood frequency but flash floods
    "Singapore": 15,  # island, well-drained — moderate flood risk
    "London": 11,  # Thames floodplain — historically flood-prone
}

CITIES = [
    {
        "name": "Mumbai",
        "lat": 19.08,
        "lon": 72.88,
        "pop_density": 20667,
        "country": "India",
    },
    {
        "name": "Chennai",
        "lat": 13.08,
        "lon": 80.27,
        "pop_density": 11600,
        "country": "India",
    },
    {
        "name": "Delhi",
        "lat": 28.61,
        "lon": 77.21,
        "pop_density": 11320,
        "country": "India",
    },
    {
        "name": "Bangkok",
        "lat": 13.75,
        "lon": 100.52,
        "pop_density": 5300,
        "country": "Thailand",
    },
    {
        "name": "Jakarta",
        "lat": -6.21,
        "lon": 106.85,
        "pop_density": 15900,
        "country": "Indonesia",
    },
    {"name": "Dubai", "lat": 25.20, "lon": 55.27, "pop_density": 748, "country": "UAE"},
    {
        "name": "Singapore",
        "lat": 1.35,
        "lon": 103.82,
        "pop_density": 8358,
        "country": "Singapore",
    },
    {
        "name": "London",
        "lat": 51.51,
        "lon": -0.13,
        "pop_density": 5701,
        "country": "UK",
    },
]


def fetch_elevation_openmeteo(lat: float, lon: float) -> float:
    """
    Fetches elevation (metres) from Open-Meteo elevation API.
    Free, no key required. Used as fallback if static dict doesn't have the city.
    """
    url = f"https://api.open-meteo.com/v1/elevation?latitude={lat}&longitude={lon}"
    try:
        resp = requests.get(url, timeout=10)
        data = resp.json()
        return float(data["elevation"][0])
    except Exception:
        return 50.0  # neutral fallback


def fetch_flood_weather(
    city: dict, start="2015-01-01", end="2023-12-31"
) -> pd.DataFrame:
    """
    Fetches hourly historical weather data relevant to flood prediction.
    Variables chosen specifically for flood risk modelling:
    - precipitation: direct flood driver
    - soil_moisture: determines surface runoff rate
    - et0_fao_evapotranspiration: water balance
    - surface_pressure, wind_speed: storm system indicators
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": city["lat"],
        "longitude": city["lon"],
        "start_date": start,
        "end_date": end,
        "hourly": [
            "precipitation",
            "rain",
            "snowfall",
            "soil_moisture_0_to_7cm",
            "soil_moisture_7_to_28cm",
            "et0_fao_evapotranspiration",
            "surface_pressure",
            "wind_speed_10m",
            "relative_humidity_2m",
            "temperature_2m",
        ],
        "timezone": "auto",
    }

    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
    hourly = response.Hourly()

    df = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                start=pd.to_datetime(hourly.Time(), unit="s"),
                end=pd.to_datetime(hourly.TimeEnd(), unit="s"),
                freq=pd.Timedelta(seconds=hourly.Interval()),
                inclusive="left",
            ),
            "precipitation_mm": hourly.Variables(0).ValuesAsNumpy(),
            "rain_mm": hourly.Variables(1).ValuesAsNumpy(),
            "snowfall_cm": hourly.Variables(2).ValuesAsNumpy(),
            "soil_moisture_0_7": hourly.Variables(3).ValuesAsNumpy(),
            "soil_moisture_7_28": hourly.Variables(4).ValuesAsNumpy(),
            "evapotranspiration": hourly.Variables(5).ValuesAsNumpy(),
            "surface_pressure": hourly.Variables(6).ValuesAsNumpy(),
            "wind_speed": hourly.Variables(7).ValuesAsNumpy(),
            "humidity": hourly.Variables(8).ValuesAsNumpy(),
            "temperature": hourly.Variables(9).ValuesAsNumpy(),
        }
    )

    df["city"] = city["name"]
    df["latitude"] = city["lat"]
    df["longitude"] = city["lon"]

    # Add elevation — static dict first, API fallback for unknown cities
    df["elevation"] = CITY_ELEVATIONS.get(
        city["name"], fetch_elevation_openmeteo(city["lat"], city["lon"])
    )

    return df


def fetch_all_flood_data():
    os.makedirs("data/raw/flood", exist_ok=True)
    all_dfs = []

    for i, city in enumerate(CITIES):
        print(f"[{i+1}/{len(CITIES)}] Fetching flood weather for {city['name']}...")
        try:
            df = fetch_flood_weather(city)
        except Exception as e:
            print(f"  ✗ Failed: {e}. Retrying after 60s...")
            time.sleep(60)
            df = fetch_flood_weather(city)

        df.to_csv(f"data/raw/flood/{city['name'].lower()}_weather.csv", index=False)
        all_dfs.append(df)
        print(
            f"  ✓ {len(df):,} hourly records | elevation={CITY_ELEVATIONS.get(city['name'], '?')}m"
        )

        if i < len(CITIES) - 1:
            print(f"  ⏳ Waiting 7s...")
            time.sleep(7)

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv("data/raw/flood/all_cities_flood_weather.csv", index=False)
    print(f"\nCombined dataset: {len(combined):,} rows across {len(CITIES)} cities")
    return combined


def fetch_usgs_streamflow(
    site_id: str, start="2015-01-01", end="2023-12-31"
) -> pd.DataFrame:
    """
    Fetches daily mean discharge (cubic feet/sec) from USGS stream gauges.
    High discharge + high rainfall = flood risk.
    """
    url = (
        f"https://waterservices.usgs.gov/nwis/dv/"
        f"?format=json&sites={site_id}"
        f"&startDT={start}&endDT={end}"
        f"&parameterCd=00060&siteStatus=all"
    )
    resp = requests.get(url)
    data = resp.json()
    values = data["value"]["timeSeries"][0]["values"][0]["value"]
    df = pd.DataFrame(values)
    df["dateTime"] = pd.to_datetime(df["dateTime"])
    df["discharge_cfs"] = pd.to_numeric(df["value"], errors="coerce")
    return df[["dateTime", "discharge_cfs"]].rename(columns={"dateTime": "timestamp"})


if __name__ == "__main__":
    fetch_all_flood_data()
