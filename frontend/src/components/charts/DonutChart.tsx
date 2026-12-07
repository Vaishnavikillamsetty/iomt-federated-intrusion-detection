import { useState } from "react";

export interface DonutSlice {
  label: string;
  value: number;
  color: string;
}

interface DonutChartProps {
  title: string;
  subtitle: string;
  slices: DonutSlice[];
  centerLabel?: string;
  unavailableReason?: string;
}

export function DonutChart({
  title,
  subtitle,
  slices,
  centerLabel,
  unavailableReason,
}: DonutChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const total = slices.reduce((sum, s) => sum + (Number.isFinite(s.value) && s.value > 0 ? s.value : 0), 0);

  const radius = 54;
  const circumference = 2 * Math.PI * radius;
  let cumulative = 0;

  return (
    <section className="card" aria-label={title}>
      <div>
        <h3 className="section-title" style={{ marginBottom: 4 }}>
          {title}
        </h3>
        <p className="muted-text">{subtitle}</p>
      </div>

      {unavailableReason ? (
        <div className="banner banner-warn" role="note">
          <span>{unavailableReason}</span>
        </div>
      ) : total <= 0 ? (
        <p className="muted-text">No data available yet.</p>
      ) : (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: 20,
          }}
        >
          <svg
            width="150"
            height="150"
            viewBox="0 0 150 150"
            role="img"
            aria-label={`${title} donut chart`}
            style={{ flexShrink: 0 }}
          >
            <title>{title}</title>
            <circle cx="75" cy="75" r={radius} fill="none" stroke="#18181b" strokeWidth="22" />
            {slices.map((s, idx) => {
              const val = Math.max(0, s.value);
              const frac = val / total;
              const dash = frac * circumference;
              const offset = -cumulative * circumference;
              cumulative += frac;
              const isHovered = hoveredIdx === idx;
              return (
                <circle
                  key={s.label}
                  cx="75"
                  cy="75"
                  r={radius}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={isHovered ? 26 : 22}
                  strokeDasharray={`${dash} ${circumference}`}
                  strokeDashoffset={offset}
                  transform="rotate(-90 75 75)"
                  tabIndex={0}
                  aria-label={`${s.label}: ${val} (${(frac * 100).toFixed(1)}%)`}
                  style={{ cursor: "pointer", transition: "stroke-width 120ms ease" }}
                  onMouseEnter={() => setHoveredIdx(idx)}
                  onMouseLeave={() => setHoveredIdx(null)}
                  onFocus={() => setHoveredIdx(idx)}
                  onBlur={() => setHoveredIdx(null)}
                >
                  <title>{`${s.label}: ${val} (${(frac * 100).toFixed(1)}%)`}</title>
                </circle>
              );
            })}
            <text
              x="75"
              y="72"
              textAnchor="middle"
              fill="#fafafa"
              fontSize="16"
              fontWeight="700"
              fontFamily="JetBrains Mono, monospace"
            >
              {hoveredIdx !== null
                ? `${((Math.max(0, slices[hoveredIdx].value) / total) * 100).toFixed(1)}%`
                : Number.isInteger(total)
                  ? String(total)
                  : total.toFixed(2)}
            </text>
            <text
              x="75"
              y="90"
              textAnchor="middle"
              fill="#a1a1aa"
              fontSize="10"
              fontWeight="600"
              fontFamily="Inter, sans-serif"
            >
              {hoveredIdx !== null ? slices[hoveredIdx].label : centerLabel ?? "Total"}
            </text>
          </svg>

          <div style={{ display: "flex", flexDirection: "column", gap: 8, flex: 1, minWidth: 160 }}>
            {slices.map((s, idx) => {
              const pct = ((Math.max(0, s.value) / total) * 100).toFixed(1);
              return (
                <div
                  key={s.label}
                  tabIndex={0}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 8,
                    padding: "4px 8px",
                    borderRadius: 4,
                    background: hoveredIdx === idx ? "#18181b" : "transparent",
                  }}
                  onMouseEnter={() => setHoveredIdx(idx)}
                  onMouseLeave={() => setHoveredIdx(null)}
                  onFocus={() => setHoveredIdx(idx)}
                  onBlur={() => setHoveredIdx(null)}
                >
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 8, fontSize: 13 }}>
                    <span
                      aria-hidden="true"
                      style={{
                        width: 10,
                        height: 10,
                        borderRadius: 2,
                        background: s.color,
                        display: "inline-block",
                      }}
                    />
                    {s.label}
                  </span>
                  <span className="mono" style={{ fontSize: 13, fontWeight: 600 }}>
                    {Number.isInteger(s.value) ? s.value : s.value.toFixed(3)} ({pct}%)
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
