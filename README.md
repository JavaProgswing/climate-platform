# Climate Adaptation Platform

### AI-driven Flood Prediction · Urban Heat Monitoring · Energy Consumption Forecasting

An end-to-end machine learning platform for climate-resilient urban planning. Three independent predictive models — trained on real-world climate datasets — served through a FastAPI backend and a React dashboard. Supports any city on Earth via live weather integration.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Tech Stack](#tech-stack)
3. [Datasets](#datasets)
4. [Models](#models)
5. [System Architecture](#system-architecture)
6. [API Reference](#api-reference)
7. [Setup & Installation](#setup--installation)
8. [Project Structure](#project-structure)
9. [Results](#results)

---

## Project Overview

Climate change poses measurable risks to urban infrastructure. This platform addresses three focus areas:

| Focus Area            | Problem                                | ML Approach                      |
| --------------------- | -------------------------------------- | -------------------------------- |
| Flood Prediction      | Predict flood events 2 days in advance | Binary classification (XGBoost)  |
| Urban Heat Monitoring | Forecast heat index and alert level    | Regression (LightGBM)            |
| Energy Forecasting    | Predict hourly grid load from weather  | Time-series (Bidirectional LSTM) |

All three models are served through a unified REST API. The React frontend allows city selection from presets or free-text search for any global city, fetching live weather data to run predictions in real time.

---

## Tech Stack

### Data Pipeline

| Tool               | Version  | Purpose                          |
| ------------------ | -------- | -------------------------------- |
| Python             | 3.12     | Core language                    |
| pandas             | 2.2.2    | Tabular data manipulation        |
| numpy              | 1.26.4   | Numerical computation            |
| xarray             | 2024.2.0 | Multi-dimensional climate arrays |
| netCDF4            | 1.6.5    | Satellite data format parsing    |
| scipy              | 1.13.0   | Scientific computing             |
| openmeteo-requests | 1.1.0    | Open-Meteo API client            |
| requests-cache     | 1.2.1    | API response caching             |
| retry-requests     | 2.0.0    | Automatic retry on API failure   |

### Machine Learning

| Tool             | Version | Purpose                                      |
| ---------------- | ------- | -------------------------------------------- |
| scikit-learn     | 1.4.2   | Preprocessing, scaling, cross-validation     |
| XGBoost          | 2.0.3   | Flood classification model                   |
| LightGBM         | 4.3.0   | Heat regression model                        |
| imbalanced-learn | 0.12.2  | SMOTE oversampling for flood class imbalance |
| TensorFlow       | 2.18.0  | Bidirectional LSTM for energy forecasting    |
| joblib           | 1.4.2   | Model serialisation                          |

### Backend

| Tool     | Version | Purpose                            |
| -------- | ------- | ---------------------------------- |
| FastAPI  | 0.111.0 | REST API framework                 |
| Uvicorn  | 0.29.0  | ASGI server                        |
| Pydantic | 2.7.1   | Request/response validation        |
| httpx    | 0.27.0  | Async HTTP client for live weather |

### Frontend

| Tool              | Version | Purpose                   |
| ----------------- | ------- | ------------------------- |
| React             | 18.2.0  | UI framework              |
| Recharts          | 2.10.3  | Energy load chart         |
| Axios             | 1.6.5   | HTTP client               |
| Syne + Space Mono | —       | Typography (Google Fonts) |

---

## Datasets

### 1. Flood Dataset

**Source 1: Open-Meteo Historical Weather API**

- URL: `https://archive-api.open-meteo.com/v1/archive`
- Type: Free, no API key required
- Coverage: 2015–2023, hourly
- Cities: Mumbai, Chennai, Delhi, Bangkok, Jakarta, Dubai, Singapore, London
- Variables collected:
  - `precipitation` (mm) — primary flood driver
  - `rain` (mm) — liquid precipitation only
  - `soil_moisture_0_to_7cm` (m³/m³) — surface saturation
  - `soil_moisture_7_to_28cm` (m³/m³) — deep layer saturation
  - `et0_fao_evapotranspiration` (mm) — water loss to atmosphere
  - `surface_pressure` (hPa) — storm system indicator
  - `wind_speed_10m` (km/h) — storm intensity
  - `relative_humidity_2m` (%) — atmospheric moisture
  - `temperature_2m` (°C) — temperature context

**Source 2: Global Flood Database (GFD) — Dartmouth Flood Observatory**

- URL: `https://raw.githubusercontent.com/cloudtostreet/MODIS_GlobalFloodDatabase/main/data/gfd_qcdatabase_2019_08_01.csv`
- Type: Free, no API key required
- Coverage: 2000–2018, global flood events
- Used for: Binary flood event labelling (flood = 1, no flood = 0)
- Labelling strategy: 2-day pre-event buffer applied to simulate early warning

**Raw dataset size:** 631,104 hourly rows across 8 cities
**After aggregation:** 26,303 daily rows
**After SMOTE:** 50,544 samples (balanced 50/50)

**Engineered features:**

- Rolling precipitation sums: 3d, 7d, 14d, 30d
- Peak hourly intensity over 3 days (flash flood indicator)
- Soil saturation ratio (0–1)
- 7-day antecedent soil wetness
- Net water balance (precipitation − evapotranspiration)
- Cyclical month and day-of-year encoding (sin/cos)
- Monsoon season flag

---

### 2. Heat Dataset

**Source: Open-Meteo Historical Weather API (Daily)**

- Same API as flood, daily resolution
- Coverage: 2015–2023
- Cities: same 8 cities
- Variables collected:
  - `temperature_2m_max/min/mean` (°C)
  - `apparent_temperature_max` (°C) — feels-like temperature
  - `sunshine_duration` (seconds)
  - `precipitation_sum` (mm)
  - `wind_speed_10m_max` (km/h)

**Raw dataset size:** 26,296 daily rows across 8 cities

**Derived features:**

- Heat Index (NOAA Rothfusz equation): combines temperature + relative humidity
  - Valid when T > 27°C; below that, heat index = actual temperature
  - Formula: `HI = -8.78 + 1.61T + 2.34RH - 0.146T·RH - 0.0123T² - 0.0164RH² + ...`
- Heat stress level (0–4): derived from heat index thresholds
- Heatwave flag: 3+ consecutive days above 35°C
- Heatwave streak: count of consecutive heatwave days
- Temperature anomaly: deviation from 30-day rolling mean
- Diurnal range: max − min temperature
- Rolling heat index: 3d, 7d means

**Stress level thresholds (NOAA standard):**
| Level | Label | Heat Index |
|---|---|---|
| 0 | Normal | < 27°C |
| 1 | Caution | 27–32°C |
| 2 | Warning | 32–39°C |
| 3 | Danger | 39–51°C |
| 4 | Extreme Danger | > 51°C |

---

### 3. Energy Dataset

**Source 1: Open Power System Data (OPSD)**

- URL: `https://data.open-power-system-data.org/time_series/latest/time_series_60min_singleindex.csv`
- Type: Free, no API key required
- Coverage: 2015–2019, hourly
- Cities: London (UK grid), Berlin (German grid), Paris (French grid)
- Variable: `actual_load_entsoe_transparency` (MW) — real metered grid consumption
- File size: ~200MB

**Source 2: Open-Meteo (paired weather)**

- Same API, hourly resolution
- Provides weather features to pair with load data

**Why only 3 cities:** Real metered grid load data is only freely available for European countries via OPSD. Asian and Middle Eastern grid operators do not publish public APIs. Synthetic data was explicitly rejected to avoid training models on self-fulfilling formulas.

**Raw dataset size:** 116,414 matched hourly rows (weather + load) across 3 cities
**After sequence building:** 115,766 sequences of shape (48, 24)

**Engineered features (24 per timestep):**

- Temperature, apparent temperature, humidity, wind speed
- Cloud cover, solar radiation, is_day flag
- Heating Degree Hours (HDH): max(18 − T, 0)
- Cooling Degree Hours (CDH): max(T − 18, 0)
- Cyclical time encoding: hour sin/cos, day-of-week sin/cos, month sin/cos
- Weekend and workday flags
- Lag features: load at t−1h, t−24h, t−168h (same hour yesterday/last week)
- Rolling load: 24h mean, 7d mean
- Rolling temperature: 6h mean, 24h mean

---

## Models

### Model 1: Flood Prediction — XGBoost Classifier

**Why XGBoost:**

- Gradient boosting iteratively corrects errors — better on rare extreme events
- Built-in feature importance reveals which variables drive flood risk
- Handles the remaining class imbalance via iterative weighting
- Faster and more accurate than Random Forest on tabular climate data

**Class imbalance handling:**
Raw flood events occur on only ~3% of days. SMOTE (Synthetic Minority Oversampling Technique) creates new synthetic flood samples by interpolating between existing flood feature vectors in feature space, bringing the ratio to 50/50 before training.

**Threshold tuning:**
Default classifiers use 0.5 as decision threshold. Missing a real flood (false negative) is far worse than a false alarm (false positive), so the threshold is tuned to maximise F2 score, which weights recall twice as heavily as precision. Final threshold: 0.613.

**Hyperparameters:**

```
n_estimators: 500        learning_rate: 0.05
max_depth: 6             subsample: 0.8
colsample_bytree: 0.8    min_child_weight: 5
reg_alpha: 0.1           reg_lambda: 1.0
early_stopping_rounds: 30
```

**Top predictive features:**

1. `longitude` — geographic flood zone positioning
2. `is_monsoon` — seasonal flood regime
3. `doy_cos` — day-of-year cyclical
4. `latitude` — geographic positioning
5. `soil_moisture_max` — ground saturation state

---

### Model 2: Urban Heat Monitoring — LightGBM Regressor

**Why LightGBM:**

- 3–5× faster training than XGBoost for this dataset size
- Leaf-wise tree growth captures finer temperature gradient patterns
- Excellent handling of continuous regression targets
- Native categorical feature support for season encoding

**Target variable:** Heat Index (°C) — a continuous regression target that simultaneously encodes both temperature and humidity risk. One model output gives both the numeric forecast and the derived alert level.

**Hyperparameters:**

```
n_estimators: 1000       learning_rate: 0.03
max_depth: 8             num_leaves: 63
subsample: 0.8           colsample_bytree: 0.8
min_child_samples: 20    reg_alpha: 0.05
reg_lambda: 0.5          early_stopping_rounds: 50
```

**Top predictive features:**

1. `heat_index` (input) — prior heat index
2. `temp_mean` — daily mean temperature
3. `temp_max` — daily maximum
4. `temp_min` — daily minimum
5. `wind_speed_max` — heat dissipation

---

### Model 3: Energy Consumption Forecasting — Bidirectional LSTM

**Why Bidirectional LSTM:**

- Energy load has strong temporal dependencies in both directions within the 48h window. Morning load depends on yesterday evening; evening load depends on this morning's pattern.
- Bidirectional processing captures these dependencies better than unidirectional LSTM.
- Transformers offer marginal improvement but require 10× more data and compute for this dataset size.

**Architecture:**

```
Input (48, 24)
  → Bidirectional LSTM(128, return_sequences=True)  — hourly pattern learning
  → BatchNormalization + Dropout(0.3)
  → Bidirectional LSTM(64, return_sequences=False)  — daily cycle learning
  → BatchNormalization + Dropout(0.3)
  → Dense(32, relu)
  → Dropout(0.2)
  → Dense(1, linear)                                — next-hour load prediction
Total parameters: 326,721
```

**Why 48-hour lookback:**

- Captures two full daily cycles
- Covers weekday→weekend transitions
- Validated as optimal window for short-term load forecasting in academic literature

**Loss function:** Huber loss — behaves like MAE for large errors (robust to load spikes) and MSE for small errors (precise around normal operation). Better than pure MSE for grid data.

**Training:**

```
Epochs: 100 (early stopping, patience=15)
Batch size: 256
Optimizer: Adam (lr=0.001)
LR scheduler: ReduceLROnPlateau (factor=0.5, patience=7)
Train/val/test split: 70/15/15 (chronological, not random)
```

Note: Chronological splitting is critical for time-series — random splits leak future data into training, producing falsely optimistic metrics.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        React Frontend                        │
│   City Selector  │  Flood Panel  │  Heat Panel  │  Energy   │
│   + City Search  │  (XGBoost)   │  (LightGBM)  │  (LSTM)   │
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP (port 3000 → 8000)
┌───────────────────────────▼─────────────────────────────────┐
│                      FastAPI Backend                         │
│  /flood/predict  │  /heat/predict  │  /energy/predict        │
│  /city/search    │  /city/analyse  │  /health                │
└──────┬───────────────────┬─────────────────────┬────────────┘
       │                   │                     │
┌──────▼──────┐   ┌────────▼────────┐   ┌────────▼────────┐
│ XGBoost     │   │ LightGBM        │   │ BiLSTM          │
│ flood_model │   │ heat_model      │   │ energy_model    │
│ .pkl        │   │ .pkl            │   │ .h5             │
└─────────────┘   └─────────────────┘   └─────────────────┘
       │
┌──────▼──────────────────────────────────────────────────────┐
│               Open-Meteo Archive API (live weather)          │
│   Geocoding → Coordinates → 30 days weather → Features       │
└─────────────────────────────────────────────────────────────┘
```

**City search flow:**

```
User types city → /city/search (geocoding)
→ User selects → /city/analyse (fetch 30d weather, build features)
→ Parallel: /flood/predict + /heat/predict + /energy/predict
→ Dashboard updates all 3 panels simultaneously
```

---

## API Reference

### `GET /health`

Returns API status and loaded models.

### `POST /flood/predict`

Predicts flood probability for a given set of weather conditions.

Input: 28 weather + soil + calendar features
Output: `flood_probability`, `risk_level` (Low/Moderate/High/Extreme), `flood_risk` (bool), `top_drivers`

### `POST /heat/predict`

Predicts heat index and stress level.

Input: 27 temperature + humidity + solar features
Output: `predicted_heat_index` (°C), `stress_level` (0–4), `stress_label`, `recommendation`

### `POST /energy/predict`

Forecasts next-hour grid load.

Input: 48-row × 24-feature sequence (48 hours of weather + time features)
Output: `predicted_load_mw`, `predicted_load_normalized` (0–1), `forecast_horizon`

### `GET /city/search?q={query}`

Geocodes a city name. Returns up to 8 candidates with coordinates and population.

### `POST /city/analyse`

Fetches 30 days of real historical weather for coordinates and builds feature vectors for all 3 models.

---

## Setup & Installation

### Prerequisites

- Python 3.12
- Node.js 18+
- WSL2 (for GPU training on Windows)

### 1. Clone and set up Python environment

```bash
git clone <repo>
cd climate-platform
pip install -r requirements.txt
```

### 2. Fetch training data

```bash
python src/data_ingestion/fetch_flood_data.py
python src/data_ingestion/fetch_heat_data.py
python src/data_ingestion/fetch_energy_data.py
```

Download GFD flood labels:

```bash
python -c "
import requests, os
os.makedirs('data/raw/flood', exist_ok=True)
r = requests.get('https://raw.githubusercontent.com/cloudtostreet/MODIS_GlobalFloodDatabase/main/data/gfd_qcdatabase_2019_08_01.csv')
open('data/raw/flood/GFD_Database.csv', 'wb').write(r.content)
"
```

### 3. Preprocess and verify

```bash
python src/preprocessing/flood_preprocess.py
python src/preprocessing/heat_preprocess.py
python src/preprocessing/energy_preprocess.py
python src/utils/verify_all.py
```

### 4. Train models

```bash
python src/training/train_flood.py
python src/training/train_heat.py
python src/training/train_energy.py   # GPU recommended (WSL2)
```

### 5. Start backend

```bash
uvicorn backend.main:app --reload --port 8000
```

### 6. Start frontend

```bash
cd frontend
npm install
npm start
```

Open `http://localhost:3000`

---

## Project Structure

```
climate-platform/
├── data/
│   ├── raw/
│   │   ├── flood/          ← hourly weather + GFD labels
│   │   ├── heat/           ← daily weather per city
│   │   └── energy/         ← OPSD load + paired weather
│   └── processed/
│       ├── flood/          ← X_flood.csv, y_flood.csv
│       ├── heat/           ← X_heat.csv, y_heat.csv
│       └── energy/         ← X_energy.npy, y_energy.npy
├── models/
│   ├── flood_model.pkl
│   ├── flood_scaler.pkl
│   ├── flood_model_metadata.json
│   ├── heat_model.pkl
│   ├── heat_scaler.pkl
│   ├── heat_model_metadata.json
│   ├── energy_model.h5
│   ├── energy_feature_scaler.pkl
│   ├── energy_load_scaler_london.pkl
│   ├── energy_load_scaler_berlin.pkl
│   └── energy_load_scaler_paris.pkl
├── src/
│   ├── data_ingestion/
│   │   ├── fetch_flood_data.py
│   │   ├── fetch_heat_data.py
│   │   └── fetch_energy_data.py
│   ├── preprocessing/
│   │   ├── flood_preprocess.py
│   │   ├── heat_preprocess.py
│   │   └── energy_preprocess.py
│   ├── training/
│   │   ├── train_flood.py
│   │   ├── train_heat.py
│   │   └── train_energy.py
│   └── utils/
│       ├── helpers.py
│       └── verify_all.py
├── backend/
│   ├── main.py
│   ├── model_loader.py
│   ├── schemas.py
│   └── routers/
│       ├── flood.py
│       ├── heat.py
│       ├── energy.py
│       └── city.py
├── frontend/
│   ├── public/index.html
│   └── src/
│       ├── App.js
│       ├── api.js
│       ├── index.css
│       └── components/
│           ├── FloodPanel.jsx
│           ├── HeatPanel.jsx
│           ├── EnergyPanel.jsx
│           └── CitySearch.jsx
├── requirements.txt
└── README.md
```

---

## Results

| Model           | Metric                 | Value           |
| --------------- | ---------------------- | --------------- |
| Flood (XGBoost) | ROC-AUC                | 0.9996          |
| Flood (XGBoost) | Cross-val AUC (5-fold) | 0.9990 ± 0.0002 |
| Flood (XGBoost) | False Negative Rate    | 0.2%            |
| Flood (XGBoost) | F2 Score               | 0.995           |
| Heat (LightGBM) | R²                     | 0.9998          |
| Heat (LightGBM) | MAE                    | 0.07°C          |
| Heat (LightGBM) | Cross-val R² (5-fold)  | 0.9999 ± 0.0000 |
| Heat (LightGBM) | Alert Level Accuracy   | 99.4%           |
| Energy (BiLSTM) | R²                     | 0.9131          |
| Energy (BiLSTM) | MAE (normalised)       | 0.035           |
| Energy (BiLSTM) | RMSE (normalised)      | 0.054           |

**Training infrastructure:**

- Flood + Heat: Intel CPU (Windows, Python 3.12)
- Energy LSTM: NVIDIA GeForce RTX 3050 6GB (WSL2 Ubuntu 24, CUDA 12)

**Data coverage:**

- 8 cities across Asia, Middle East, and Europe
- 9 years of historical weather (2015–2023)
- 638 real flood events from GFD
- 116,414 real metered energy load records from OPSD

---

_Built for the AI-driven Climate Adaptation Platform problem statement._
