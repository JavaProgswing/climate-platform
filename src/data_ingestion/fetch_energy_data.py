# src/data_ingestion/fetch_energy_data.py
# Energy forecasting uses ONLY real metered OPSD data.
# No synthetic generation. No fake numbers.

import openmeteo_requests
import requests_cache
from retry_requests import retry
import pandas as pd
import requests
import time
import os

# ── Only cities where real grid load data exists (OPSD) ──────────────
# These map exactly to OPSD column names.
ENERGY_CITIES = [
    {
        "name": "London",
        "lat": 51.51,
        "lon": -0.13,
        "pop_density": 5701,
        "country": "UK",
        "opsd_col": "GB_GBN_load_actual_entsoe_transparency",
    },
    {
        "name": "Berlin",
        "lat": 52.52,
        "lon": 13.41,
        "pop_density": 4090,
        "country": "Germany",
        "opsd_col": "DE_load_actual_entsoe_transparency",
    },
    {
        "name": "Paris",
        "lat": 48.85,
        "lon": 2.35,
        "pop_density": 20000,
        "country": "France",
        "opsd_col": "FR_load_actual_entsoe_transparency",
    },
]

cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)


# ─────────────────────────────────────────────────────────────────────
# STEP 1: Download OPSD (one file, all 3 cities inside it)
# ─────────────────────────────────────────────────────────────────────


def download_opsd() -> pd.DataFrame:
    """
    Downloads the OPSD hourly time series file.
    One download gives us real metered load for all 3 cities.
    File size ~200MB — cached locally after first download.
    """
    opsd_path = "data/raw/energy/opsd_timeseries.csv"
    os.makedirs("data/raw/energy", exist_ok=True)

    if os.path.exists(opsd_path):
        print("✓ OPSD file already downloaded, loading from cache...")
    else:
        url = (
            "https://data.open-power-system-data.org/time_series/latest/"
            "time_series_60min_singleindex.csv"
        )
        print("Downloading OPSD dataset (~200MB)...")
        with requests.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(opsd_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        print("✓ OPSD downloaded")

    # Load only the columns we need
    load_cols = [c["opsd_col"] for c in ENERGY_CITIES]
    df = pd.read_csv(
        opsd_path,
        parse_dates=["utc_timestamp"],
        usecols=["utc_timestamp"] + load_cols,
        low_memory=False,
    )
    df = df.rename(columns={"utc_timestamp": "timestamp"})
    df["timestamp"] = df["timestamp"].dt.tz_localize(None)

    print(
        f"✓ OPSD loaded: {len(df):,} hourly rows from "
        f"{df['timestamp'].min().date()} to {df['timestamp'].max().date()}"
    )
    return df


# ─────────────────────────────────────────────────────────────────────
# STEP 2: Fetch real weather for each city from Open-Meteo
# ─────────────────────────────────────────────────────────────────────


def fetch_city_weather(
    city: dict, start="2015-01-01", end="2023-12-31"
) -> pd.DataFrame:
    """
    Fetches real hourly weather for a city.
    This is the feature data — the energy load is the label.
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
            "relative_humidity_2m",
            "wind_speed_10m",
            "cloud_cover",
            "shortwave_radiation",
            "is_day",
        ],
        "timezone": "auto",
    }

    responses = openmeteo.weather_api(url, params=params)
    r = responses[0]
    h = r.Hourly()

    df = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                start=pd.to_datetime(h.Time(), unit="s"),
                end=pd.to_datetime(h.TimeEnd(), unit="s"),
                freq=pd.Timedelta(seconds=h.Interval()),
                inclusive="left",
            ),
            "temperature": h.Variables(0).ValuesAsNumpy(),
            "apparent_temp": h.Variables(1).ValuesAsNumpy(),
            "humidity": h.Variables(2).ValuesAsNumpy(),
            "wind_speed": h.Variables(3).ValuesAsNumpy(),
            "cloud_cover": h.Variables(4).ValuesAsNumpy(),
            "solar_radiation": h.Variables(5).ValuesAsNumpy(),
            "is_day": h.Variables(6).ValuesAsNumpy(),
        }
    )

    df["city"] = city["name"]
    df["pop_density"] = city["pop_density"]
    df["country"] = city["country"]
    return df


# ─────────────────────────────────────────────────────────────────────
# STEP 3: Merge real load + real weather, save per city
# ─────────────────────────────────────────────────────────────────────


def fetch_all_energy_data():
    os.makedirs("data/raw/energy", exist_ok=True)

    # Download OPSD once
    opsd = download_opsd()

    all_dfs = []

    for i, city in enumerate(ENERGY_CITIES):
        print(f"\n[{i+1}/{len(ENERGY_CITIES)}] Processing {city['name']}...")

        # Fetch real weather
        try:
            weather = fetch_city_weather(city)
        except Exception as e:
            print(f"  ✗ Weather fetch failed: {e}. Retrying after 60s...")
            time.sleep(60)
            weather = fetch_city_weather(city)

        # Extract this city's real load from OPSD
        city_load = opsd[["timestamp", city["opsd_col"]]].copy()
        city_load = city_load.rename(columns={city["opsd_col"]: "energy_load_mw"})
        city_load = city_load.dropna(subset=["energy_load_mw"])

        # Merge weather + load on timestamp
        merged = pd.merge(weather, city_load, on="timestamp", how="inner")

        # How much data did we match?
        match_pct = len(merged) / len(weather) * 100
        print(f"  ✓ Weather rows:    {len(weather):,}")
        print(f"  ✓ OPSD load rows:  {len(city_load):,}")
        print(f"  ✓ Merged rows:     {len(merged):,} ({match_pct:.1f}% match)")
        print(
            f"  ✓ Load range:      {merged['energy_load_mw'].min():.0f} – "
            f"{merged['energy_load_mw'].max():.0f} MW"
        )

        merged.to_csv(f"data/raw/energy/{city['name'].lower()}_energy.csv", index=False)
        all_dfs.append(merged)

        if i < len(ENERGY_CITIES) - 1:
            print(f"  ⏳ Waiting 7s before next request...")
            time.sleep(7)

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv("data/raw/energy/all_cities_energy.csv", index=False)

    print(f"\n✅ Energy data complete: {len(combined):,} total rows")
    print(f"   Cities: {combined['city'].unique()}")

    return combined


if __name__ == "__main__":
    fetch_all_energy_data()
