// src/components/FloodPanel.jsx
import React from "react";

const RISK = {
  Low: { color: "#00ff88", bg: "rgba(0,255,136,0.12)" },
  Moderate: { color: "#ffe135", bg: "rgba(255,225,53,0.12)" },
  High: { color: "#ff7b2c", bg: "rgba(255,123,44,0.12)" },
  Extreme: { color: "#ff3b5c", bg: "rgba(255,59,92,0.12)" },
};

export default function FloodPanel({ data, loading }) {
  const r = data ? RISK[data.risk_level] || RISK.Low : null;
  const pct = data ? Math.round(data.flood_probability * 100) : 0;
  const threshPct = data ? Math.round(data.threshold_used * 100) : 61;
  const maxDriver = data ? Math.max(...Object.values(data.top_drivers)) : 1;

  return (
    <div className="panel">
      <div className="ph">
        <div className="ph-title">
          <span>🌊</span> Flood Risk
        </div>
        {data && (
          <span className="ph-tag" style={{ color: r.color }}>
            {data.risk_level}
          </span>
        )}
      </div>

      <div className="pb">
        {loading && (
          <div className="loading">
            <div className="spinner" />
            <span>Analysing...</span>
          </div>
        )}
        {!loading && !data && (
          <div className="empty">
            Select a city above
            <br />
            to run flood risk analysis
          </div>
        )}

        {!loading && data && (
          <>
            {/* Probability */}
            <div style={{ display: "flex", alignItems: "baseline", gap: 5 }}>
              <span className="big-num" style={{ color: r.color }}>
                {pct}
              </span>
              <span className="big-unit">%</span>
            </div>
            <div className="big-label">Flood probability</div>

            {/* Bar */}
            <div className="prob-track">
              <div
                className="prob-fill"
                style={{ width: `${pct}%`, background: r.color }}
              />
              <div className="thresh-line" style={{ left: `${threshPct}%` }} />
            </div>
            <div className="prob-labels">
              <span>0%</span>
              <span style={{ color: "var(--t3)" }}>threshold {threshPct}%</span>
              <span>100%</span>
            </div>

            {/* Badge */}
            <div
              className="alert-badge"
              style={{ color: r.color, background: r.bg }}
            >
              <div className="badge-dot" />
              {data.flood_risk ? "FLOOD ALERT ACTIVE" : "NO ACTIVE ALERT"}
            </div>

            <div className="divider" />
            <div className="section-label">Top contributing factors</div>

            {Object.entries(data.top_drivers).map(([k, v]) => (
              <div className="driver-row" key={k}>
                <div className="driver-name">{k.replace(/_/g, " ")}</div>
                <div className="dbar-track">
                  <div
                    className="dbar-fill"
                    style={{
                      width: `${(v / maxDriver) * 100}%`,
                      background: r.color,
                    }}
                  />
                </div>
                <div className="driver-val">{v.toFixed(3)}</div>
              </div>
            ))}
          </>
        )}
      </div>
    </div>
  );
}
