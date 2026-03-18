# src/data_ingestion/fetch_heat_data.py

import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry
import os
import time

cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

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


def fetch_heat_data(city: dict, start="2015-01-01", end="2023-12-31") -> pd.DataFrame:
    """
    Variables for Urban Heat Island detection:
    - temperature_2m: air temp (primary target)
    - apparent_temperature: feels-like temp (heat stress)
    - surface_temperature: land surface temp (LST)
    - direct_radiation + diffuse_radiation: solar input
    - shortwave_radiation: determines heating
    - wind_speed_10m: heat dissipation
    - cloud_cover: insulation effect
    - dewpoint_2m: humidity contribution
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": city["lat"],
        "longitude": city["lon"],
        "start_date": start,
        "end_date": end,
        "hourly": [
            "temperature_2m",
            "apparent_temperature",
            "surface_temperature",
            "direct_radiation",
            "diffuse_radiation",
            "shortwave_radiation_instant",
            "wind_speed_10m",
            "cloud_cover",
            "dewpoint_2m",
            "relative_humidity_2m",
            "precipitation",
        ],
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "temperature_2m_mean",
            "apparent_temperature_max",
            "sunshine_duration",
            "precipitation_sum",
            "wind_speed_10m_max",
        ],
        "timezone": "auto",
    }

    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]

    # Daily data (easier for heat stress modeling)
    daily = response.Daily()
    df = pd.DataFrame(
        {
            "date": pd.date_range(
                start=pd.to_datetime(daily.Time(), unit="s"),
                end=pd.to_datetime(daily.TimeEnd(), unit="s"),
                freq=pd.Timedelta(seconds=daily.Interval()),
                inclusive="left",
            ),
            "temp_max": daily.Variables(0).ValuesAsNumpy(),
            "temp_min": daily.Variables(1).ValuesAsNumpy(),
            "temp_mean": daily.Variables(2).ValuesAsNumpy(),
            "apparent_temp_max": daily.Variables(3).ValuesAsNumpy(),
            "sunshine_duration_s": daily.Variables(4).ValuesAsNumpy(),
            "precipitation_sum": daily.Variables(5).ValuesAsNumpy(),
            "wind_speed_max": daily.Variables(6).ValuesAsNumpy(),
        }
    )

    df["city"] = city["name"]
    df["latitude"] = city["lat"]
    df["longitude"] = city["lon"]
    df["pop_density"] = city["pop_density"]
    return df


def fetch_all_heat_data():
    os.makedirs("data/raw/heat", exist_ok=True)
    all_dfs = []

    for i, city in enumerate(CITIES):
        print(f"[{i+1}/{len(CITIES)}] Fetching heat data for {city['name']}...")

        try:
            df = fetch_heat_data(city)
            df.to_csv(f"data/raw/heat/{city['name'].lower()}_heat.csv", index=False)
            all_dfs.append(df)
            print(f"  ✓ {len(df)} daily records")
        except Exception as e:
            print(f"  ✗ Failed for {city['name']}: {e}")
            print(f"  ↻ Retrying after 60s...")
            time.sleep(60)
            df = fetch_heat_data(city)  # one retry
            df.to_csv(f"data/raw/heat/{city['name'].lower()}_heat.csv", index=False)
            all_dfs.append(df)

        # Always wait 7 seconds between cities (stays under 10 req/min)
        if i < len(CITIES) - 1:
            print(f"  ⏳ Waiting 7s before next request...")
            time.sleep(7)

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv("data/raw/heat/all_cities_heat.csv", index=False)
    return combined


if __name__ == "__main__":
    fetch_all_heat_data()
