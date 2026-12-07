import { useState } from "react";

export interface LinePoint {
  xLabel: string;
  yValue: number;
}

interface LineChartProps {
  title: string;
  subtitle: string;
  points: LinePoint[];
  color: string;
  unit?: string;
  minY?: number;
  maxY?: number;
  emptyMessage?: string;
}

export function LineChart({
  title,
  subtitle,
  points,
  color,
  unit = "%",
  minY = 0,
  maxY = 100,
  emptyMessage = "Waiting for collected measurements...",
}: LineChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const width = 560;
  const height = 190;
  const padL = 46;
  const padR = 16;
  const padT = 14;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const spanY = maxY - minY > 0 ? maxY - minY : 1;

  const coords = points.map((pt, idx) => {
    const x = points.length <= 1 ? padL + plotW / 2 : padL + (idx / (points.length - 1)) * plotW;
    const clampedY = Math.max(minY, Math.min(maxY, pt.yValue));
    const y = padT + plotH * (1 - (clampedY - minY) / spanY);
    return { x, y, ...pt };
  });

  const polylinePts = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");

  return (
    <section className="card" aria-label={title}>
      <div className="card-header-row">
        <div>
          <h3 className="section-title" style={{ marginBottom: 4 }}>
            {title}
          </h3>
          <p className="muted-text">{subtitle}</p>
        </div>
        {hoveredIdx !== null && coords[hoveredIdx] && (
          <span className="badge badge-info mono">
            {coords[hoveredIdx].xLabel}: {coords[hoveredIdx].yValue.toFixed(2)}
            {unit}
          </span>
        )}
      </div>

      {points.length === 0 ? (
        <p className="muted-text">{emptyMessage}</p>
      ) : (
        <svg
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`${title} line chart`}
          style={{ width: "100%", height: "auto", display: "block" }}
        >
          <title>{title}</title>
            {[0, 0.5, 1].map((frac) => {
              const val = minY + spanY * frac;
              const y = padT + plotH * (1 - frac);
              return (
                <g key={frac}>
                  <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#27272a" strokeWidth="1" />
                  <text
                    x={padL - 6}
                    y={y + 4}
                    textAnchor="end"
                    fill="#a1a1aa"
                    fontSize="11"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {val.toFixed(maxY <= 1 ? 2 : 0)}
                    {unit}
                  </text>
                </g>
              );
            })}

          {coords.length >= 2 && (
            <polyline fill="none" stroke={color} strokeWidth="2" points={polylinePts} />
          )}

          {coords.map((c, idx) => (
            <circle
              key={`${c.xLabel}-${idx}`}
              cx={c.x}
              cy={c.y}
              r={hoveredIdx === idx ? 5.5 : 3.5}
              fill={color}
              stroke="#111114"
              strokeWidth="1.5"
              tabIndex={0}
              aria-label={`${c.xLabel}: ${c.yValue.toFixed(2)}${unit}`}
              style={{ cursor: "pointer" }}
              onMouseEnter={() => setHoveredIdx(idx)}
              onMouseLeave={() => setHoveredIdx(null)}
              onFocus={() => setHoveredIdx(idx)}
              onBlur={() => setHoveredIdx(null)}
            >
              <title>{`${c.xLabel}: ${c.yValue.toFixed(2)}${unit}`}</title>
            </circle>
          ))}

          {coords.length > 0 && (
            <>
              <text
                x={padL}
                y={height - 6}
                fill="#a1a1aa"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                {coords[0].xLabel}
              </text>
              {coords.length > 1 && (
                <text
                  x={width - padR}
                  y={height - 6}
                  textAnchor="end"
                  fill="#a1a1aa"
                  fontSize="10"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {coords[coords.length - 1].xLabel}
                </text>
              )}
            </>
          )}
        </svg>
      )}
    </section>
  );
}
