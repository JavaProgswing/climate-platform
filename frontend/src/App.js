// src/App.js
import React, { useState, useEffect, useCallback } from "react";
import "./index.css";
import FloodPanel from "./components/FloodPanel";
import HeatPanel from "./components/HeatPanel";
import EnergyPanel from "./components/EnergyPanel";
import CitySearch from "./components/CitySearch";
import {
  CITIES,
  predictFlood,
  predictHeat,
  predictEnergy,
  getHealth,
  analyseCustomCity,
} from "./api";

function Clock() {
  const [t, setT] = useState(new Date());
  useEffect(() => {
    const id = setInterval(() => setT(new Date()), 1000);
    return () => clearInterval(id);
  }, []);
  return <span className="clock">{t.toUTCString().slice(0, 25)} UTC</span>;
}

export default function App() {
  const [city, setCity] = useState(null);
  const [floodData, setFloodData] = useState(null);
  const [heatData, setHeatData] = useState(null);
  const [energyData, setEnergyData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [apiOnline, setApiOnline] = useState(false);
  const [error, setError] = useState(null);

  // Health check on mount
  useEffect(() => {
    getHealth()
      .then(() => setApiOnline(true))
      .catch(() => setApiOnline(false));
  }, []);

  const runPredictions = useCallback(async (c) => {
    setLoading(true);
    setError(null);
    setFloodData(null);
    setHeatData(null);
    setEnergyData(null);

    try {
      const [flood, heat, energy] = await Promise.all([
        predictFlood(c),
        predictHeat(c),
        predictEnergy(c),
      ]);
      setFloodData(flood);
      setHeatData(heat);
      setEnergyData(energy);
    } catch (e) {
      setError(e.response?.data?.detail || e.message || "API error");
    } finally {
      setLoading(false);
    }
  }, []);

  const handleCity = (c) => {
    setCity(c);
    runPredictions(c);
  };

  const handleCustomCity = async (candidate) => {
    setCity(`${candidate.name}, ${candidate.country}`);
    setLoading(true);
    setError(null);
    setFloodData(null);
    setHeatData(null);
    setEnergyData(null);
    try {
      const { flood, heat, energy } = await analyseCustomCity(candidate);
      setFloodData(flood);
      setHeatData(heat);
      setEnergyData(energy);
    } catch (e) {
      setError(e.response?.data?.detail || e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      {/* Top bar */}
      <header className="topbar">
        <div className="logo">
          <div className="live-dot" />
          Climate Adaptation Platform
        </div>
        <div className="topbar-right">
          <span className={`status-pill ${apiOnline ? "online" : ""}`}>
            {apiOnline ? "● API ONLINE" : "○ API OFFLINE"}
          </span>
          <Clock />
        </div>
      </header>

      <main className="main">
        {/* City selector */}
        <div className="city-bar">
          <div
            style={{
              display: "flex",
              alignItems: "flex-end",
              justifyContent: "space-between",
              flexWrap: "wrap",
              gap: 12,
              marginBottom: 10,
            }}
          >
            <div className="bar-label" style={{ marginBottom: 0 }}>
              Select or search a city
            </div>
            <CitySearch onSelect={handleCustomCity} disabled={loading} />
          </div>
          <div className="city-list">
            {CITIES.map((c) => (
              <button
                key={c}
                className={`city-btn ${city === c ? "active" : ""}`}
                onClick={() => handleCity(c)}
                disabled={loading}
              >
                {c}
              </button>
            ))}
          </div>
        </div>

        {/* Error */}
        {error && (
          <div
            style={{
              color: "var(--red)",
              background: "rgba(255,59,92,0.1)",
              border: "1px solid var(--red)",
              borderRadius: 6,
              padding: "10px 16px",
              marginBottom: 16,
              fontSize: 12,
            }}
          >
            ⚠ {error} — make sure the FastAPI backend is running on port 8000
          </div>
        )}

        {/* Dashboard */}
        <div className="grid">
          <FloodPanel data={floodData} loading={loading} />
          <HeatPanel data={heatData} loading={loading} />
          <EnergyPanel data={energyData} loading={loading} />
        </div>

        {/* Info bar */}
        {(floodData || heatData || energyData) && (
          <div className="bottom-row">
            <div className="info-panel">
              <div className="info-block">
                <div className="info-label">Selected City</div>
                <div className="info-value">
                  <span>{city}</span>
                </div>
              </div>
              {floodData && (
                <div className="info-block">
                  <div className="info-label">Flood Model</div>
                  <div className="info-value">
                    XGBoost · AUC <span>0.9996</span>
                  </div>
                </div>
              )}
              {heatData && (
                <div className="info-block">
                  <div className="info-label">Heat Model</div>
                  <div className="info-value">
                    LightGBM · R² <span>0.9998</span>
                  </div>
                </div>
              )}
              {energyData && (
                <div className="info-block">
                  <div className="info-label">Energy Model</div>
                  <div className="info-value">
                    BiLSTM · R² <span>0.9131</span>
                  </div>
                </div>
              )}
              <div className="info-block">
                <div className="info-label">Data Source</div>
                <div className="info-value">
                  Open-Meteo · GFD · <span>OPSD</span>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
