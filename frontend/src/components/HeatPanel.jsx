// src/components/HeatPanel.jsx
import React from "react";

const LEVELS = [
  { label: "Normal", color: "#22c55e", range: "< 27°C" },
  { label: "Caution", color: "#eab308", range: "27–32°C" },
  { label: "Warning", color: "#f97316", range: "32–39°C" },
  { label: "Danger", color: "#ef4444", range: "39–51°C" },
  { label: "Extreme Danger", color: "#bf5fff", range: "> 51°C" },
];

const RECS = [
  "No heat concerns. Normal outdoor activity is safe.",
  "Stay hydrated. Limit strenuous activity during peak afternoon hours.",
  "Avoid prolonged outdoor exposure 11am–4pm. Use fans or AC.",
  "Stay indoors with cooling. Risk of heat cramps and exhaustion is high.",
  "Extreme danger. Stay indoors, use AC, check on vulnerable individuals.",
];

function ArcGauge({ value, color }) {
  const S = 156,
    cx = S / 2,
    cy = S / 2,
    r = 60;
  const toRad = (d) => (d * Math.PI) / 180;
  const pt = (a) => ({
    x: cx + r * Math.cos(toRad(a)),
    y: cy + r * Math.sin(toRad(a)),
  });
  const a0 = -215,
    a1 = 35,
    total = a1 - a0;
  const s = pt(a0),
    e = pt(a1);
  const track = `M ${s.x} ${s.y} A ${r} ${r} 0 1 1 ${e.x} ${e.y}`;
  const fillA = a0 + (Math.min(value, 80) / 80) * total;
  const fe = pt(fillA);
  const large = fillA - a0 > 180 ? 1 : 0;
  const fill = `M ${s.x} ${s.y} A ${r} ${r} 0 ${large} 1 ${fe.x} ${fe.y}`;

  return (
    <svg width={S} height={S} style={{ overflow: "visible" }}>
      <path
        d={track}
        fill="none"
        stroke="var(--border)"
        strokeWidth="7"
        strokeLinecap="round"
      />
      <path
        d={fill}
        fill="none"
        stroke={color}
        strokeWidth="7"
        strokeLinecap="round"
        style={{
          filter: `drop-shadow(0 0 5px ${color}99)`,
          transition: "all 0.9s cubic-bezier(0.16,1,0.3,1)",
        }}
      />
      <text
        x={cx}
        y={cy - 4}
        textAnchor="middle"
        fill={color}
        fontSize="28"
        fontFamily="'Syne',sans-serif"
        fontWeight="800"
      >
        {value.toFixed(1)}
      </text>
      <text
        x={cx}
        y={cy + 15}
        textAnchor="middle"
        fill="var(--t3)"
        fontSize="10"
        fontFamily="'Space Mono',monospace"
      >
        °C HEAT INDEX
      </text>
    </svg>
  );
}

export default function HeatPanel({ data, loading }) {
  const lv = data ? LEVELS[data.stress_level] : null;

  return (
    <div className="panel">
      <div className="ph">
        <div className="ph-title">
          <span>🌡️</span> Urban Heat
        </div>
        {data && (
          <span className="ph-tag" style={{ color: lv.color }}>
            {data.stress_label}
          </span>
        )}
      </div>

      <div className="pb">
        {loading && (
          <div className="loading">
            <div className="spinner" />
            <span>Computing heat stress...</span>
          </div>
        )}
        {!loading && !data && (
          <div className="empty">
            Select a city above
            <br />
            to run heat stress analysis
          </div>
        )}

        {!loading && data && (
          <>
            <div className="gauge-wrap">
              <ArcGauge value={data.predicted_heat_index} color={lv.color} />
            </div>
            <div
              style={{
                fontSize: 10,
                color: "var(--t3)",
                textAlign: "center",
                marginTop: -4,
                marginBottom: 8,
              }}
            >
              24-HOUR AHEAD FORECAST
            </div>

            {/* Level strips */}
            <div className="stress-strips">
              {LEVELS.map((l, i) => (
                <div
                  key={i}
                  className={`strip ${i <= data.stress_level ? "on" : ""}`}
                  style={{ background: l.color }}
                />
              ))}
            </div>

            {/* Stats grid */}
            <div className="heat-grid">
              <div className="heat-cell">
                <div className="heat-val" style={{ color: lv.color }}>
                  {data.stress_level} / 4
                </div>
                <div className="heat-lbl">Stress Level</div>
              </div>
              <div className="heat-cell">
                <div
                  className="heat-val"
                  style={{ color: data.is_heatwave ? "#ff7b2c" : "var(--t2)" }}
                >
                  {data.is_heatwave ? "ACTIVE" : "NONE"}
                </div>
                <div className="heat-lbl">Heatwave</div>
              </div>
            </div>

            {/* Recommendation */}
            <div className="rec-box" style={{ color: lv.color }}>
              {data.recommendation}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
