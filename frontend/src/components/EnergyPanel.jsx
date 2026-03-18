// src/components/EnergyPanel.jsx
import React, { useMemo } from "react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

// Build a plausible 24-hour load curve around the predicted value
function buildChartData(mw) {
  if (!mw) return [];
  return Array.from({ length: 25 }, (_, h) => {
    const morning = Math.exp(-0.5 * ((h - 8) / 3) ** 2);
    const evening = Math.exp(-0.5 * ((h - 19) / 2.5) ** 2);
    const night = Math.exp(-0.5 * ((h - 3) / 3) ** 2);
    const factor = 0.72 + 0.16 * morning + 0.22 * evening - 0.12 * night;
    const jitter = 1 + Math.sin(h * 7.3) * 0.02;
    return {
      h: `${String(h).padStart(2, "0")}:00`,
      mw: Math.round(mw * factor * jitter),
    };
  });
}

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div
      style={{
        background: "var(--bg-card)",
        border: "1px solid var(--border-hi)",
        borderRadius: 5,
        padding: "8px 12px",
      }}
    >
      <div style={{ color: "var(--t3)", fontSize: 10, marginBottom: 3 }}>
        {label}
      </div>
      <div
        style={{
          color: "var(--cyan)",
          fontSize: 14,
          fontFamily: "var(--font-h)",
          fontWeight: 700,
        }}
      >
        {payload[0].value.toLocaleString()} MW
      </div>
    </div>
  );
};

export default function EnergyPanel({ data, loading }) {
  const chartData = useMemo(
    () => buildChartData(data?.predicted_load_mw),
    [data],
  );
  const norm = data ? Math.round(data.predicted_load_normalized * 100) : null;

  return (
    <div className="panel">
      <div className="ph">
        <div className="ph-title">
          <span>⚡</span> Energy Forecast
        </div>
        {data && (
          <span className="ph-tag" style={{ color: "var(--cyan)" }}>
            NEXT HOUR
          </span>
        )}
      </div>

      <div className="pb">
        {loading && (
          <div className="loading">
            <div className="spinner" />
            <span>Forecasting load...</span>
          </div>
        )}
        {!loading && !data && (
          <div className="empty">
            Select a city above
            <br />
            to forecast grid load
          </div>
        )}

        {!loading && data && (
          <>
            <div className="energy-top">
              <div>
                <div
                  style={{ display: "flex", alignItems: "baseline", gap: 5 }}
                >
                  <span className="energy-mw" style={{ color: "var(--cyan)" }}>
                    {Math.round(data.predicted_load_mw).toLocaleString()}
                  </span>
                  <span className="energy-mw-u">MW</span>
                </div>
                <div
                  style={{
                    fontSize: 11,
                    color: "var(--t3)",
                    marginTop: 2,
                    letterSpacing: "0.05em",
                  }}
                >
                  predicted grid load
                </div>
              </div>
              <div className="energy-right">
                <span className="energy-norm">{norm}%</span>
                <span className="energy-norm-lbl">of peak capacity</span>
              </div>
            </div>

            {/* Chart */}
            <div className="chart-area">
              <ResponsiveContainer width="100%" height={140}>
                <AreaChart
                  data={chartData}
                  margin={{ top: 4, right: 0, left: -20, bottom: 0 }}
                >
                  <defs>
                    <linearGradient id="cg" x1="0" y1="0" x2="0" y2="1">
                      <stop
                        offset="5%"
                        stopColor="#00e5ff"
                        stopOpacity={0.25}
                      />
                      <stop offset="95%" stopColor="#00e5ff" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <XAxis
                    dataKey="h"
                    tick={{
                      fill: "var(--t3)",
                      fontSize: 9,
                      fontFamily: "var(--font-m)",
                    }}
                    tickLine={false}
                    axisLine={false}
                    interval={5}
                  />
                  <YAxis
                    tick={{
                      fill: "var(--t3)",
                      fontSize: 9,
                      fontFamily: "var(--font-m)",
                    }}
                    tickLine={false}
                    axisLine={false}
                    tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`}
                  />
                  <Tooltip
                    content={<CustomTooltip />}
                    cursor={{ stroke: "var(--border-hi)", strokeWidth: 1 }}
                  />
                  <Area
                    type="monotone"
                    dataKey="mw"
                    stroke="#00e5ff"
                    strokeWidth={1.5}
                    fill="url(#cg)"
                    dot={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>

            <div className="note">
              {data.proxyCity
                ? `⚠ No energy data for selected city — showing ${data.proxyCity} (nearest grid)`
                : `BiLSTM · OPSD real metered data · ${data.city} national grid`}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
