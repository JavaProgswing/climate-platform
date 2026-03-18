// src/components/CitySearch.jsx
import React, { useState, useRef, useEffect } from "react";
import axios from "axios";

const api = axios.create({ baseURL: "http://localhost:8000", timeout: 10000 });

export default function CitySearch({ onSelect, disabled }) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [open, setOpen] = useState(false);
  const debounceRef = useRef(null);
  const wrapRef = useRef(null);

  // Close dropdown on outside click
  useEffect(() => {
    const handler = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target))
        setOpen(false);
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, []);

  const handleInput = (e) => {
    const val = e.target.value;
    setQuery(val);
    clearTimeout(debounceRef.current);

    if (val.length < 2) {
      setResults([]);
      setOpen(false);
      return;
    }

    debounceRef.current = setTimeout(async () => {
      setLoading(true);
      try {
        const res = await api.get(`/city/search?q=${encodeURIComponent(val)}`);
        setResults(res.data);
        setOpen(true);
      } catch {
        setResults([]);
      } finally {
        setLoading(false);
      }
    }, 350); // debounce 350ms
  };

  const handleSelect = (city) => {
    setQuery(`${city.name}, ${city.country}`);
    setOpen(false);
    setResults([]);
    onSelect(city);
  };

  return (
    <div ref={wrapRef} style={{ position: "relative", width: 320 }}>
      <div style={{ position: "relative" }}>
        <input
          value={query}
          onChange={handleInput}
          disabled={disabled}
          placeholder="Search any city worldwide..."
          style={{
            width: "100%",
            background: "var(--bg-card)",
            border: "1px solid var(--border-hi)",
            borderRadius: 5,
            color: "var(--t1)",
            fontFamily: "var(--font-m)",
            fontSize: 12,
            padding: "8px 36px 8px 12px",
            outline: "none",
            letterSpacing: "0.03em",
            transition: "border-color 0.15s",
          }}
          onFocus={(e) => (e.target.style.borderColor = "var(--cyan)")}
          onBlur={(e) => (e.target.style.borderColor = "var(--border-hi)")}
        />
        {/* Search icon / spinner */}
        <div
          style={{
            position: "absolute",
            right: 10,
            top: "50%",
            transform: "translateY(-50%)",
            color: "var(--t3)",
            fontSize: 13,
            pointerEvents: "none",
          }}
        >
          {loading ? (
            <div className="spinner" style={{ width: 14, height: 14 }} />
          ) : (
            "⌕"
          )}
        </div>
      </div>

      {/* Dropdown */}
      {open && results.length > 0 && (
        <div
          style={{
            position: "absolute",
            top: "calc(100% + 4px)",
            left: 0,
            right: 0,
            background: "var(--bg-card)",
            border: "1px solid var(--border-hi)",
            borderRadius: 6,
            zIndex: 200,
            boxShadow: "0 8px 24px rgba(0,0,0,0.5)",
            overflow: "hidden",
          }}
        >
          {results.map((c, i) => (
            <div
              key={i}
              onClick={() => handleSelect(c)}
              style={{
                padding: "9px 14px",
                cursor: "pointer",
                borderBottom:
                  i < results.length - 1 ? "1px solid var(--border)" : "none",
                transition: "background 0.12s",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
              }}
              onMouseEnter={(e) =>
                (e.currentTarget.style.background = "var(--bg-panel)")
              }
              onMouseLeave={(e) =>
                (e.currentTarget.style.background = "transparent")
              }
            >
              <div>
                <div
                  style={{
                    fontSize: 13,
                    color: "var(--t1)",
                    letterSpacing: "0.03em",
                  }}
                >
                  {c.name}
                  {c.admin1 && (
                    <span style={{ color: "var(--t3)", fontSize: 11 }}>
                      , {c.admin1}
                    </span>
                  )}
                </div>
                <div style={{ fontSize: 10, color: "var(--t3)", marginTop: 1 }}>
                  {c.country}
                </div>
              </div>
              <div
                style={{
                  fontSize: 10,
                  color: "var(--t3)",
                  textAlign: "right",
                  flexShrink: 0,
                  marginLeft: 12,
                }}
              >
                {c.latitude.toFixed(2)}°, {c.longitude.toFixed(2)}°
                {c.population && (
                  <div>{(c.population / 1000).toFixed(0)}k pop</div>
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      {open && results.length === 0 && !loading && query.length >= 2 && (
        <div
          style={{
            position: "absolute",
            top: "calc(100% + 4px)",
            left: 0,
            right: 0,
            background: "var(--bg-card)",
            border: "1px solid var(--border-hi)",
            borderRadius: 6,
            padding: "12px 14px",
            fontSize: 12,
            color: "var(--t3)",
          }}
        >
          No cities found for "{query}"
        </div>
      )}
    </div>
  );
}
