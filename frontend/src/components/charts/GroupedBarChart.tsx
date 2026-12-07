import { useState } from "react";

export interface GroupedBarSeries {
  name: string;
  color: string;
  values: number[];
}

interface GroupedBarChartProps {
  title: string;
  subtitle: string;
  categories: string[];
  series: GroupedBarSeries[];
  yLabel?: string;
}

export function GroupedBarChart({
  title,
  subtitle,
  categories,
  series,
  yLabel = "Score (%)",
}: GroupedBarChartProps) {
  const [hovered, setHovered] = useState<{ cat: string; ser: string; val: number } | null>(null);

  const width = 620;
  const height = 240;
  const padL = 48;
  const padR = 16;
  const padT = 16;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const groupW = categories.length > 0 ? plotW / categories.length : plotW;
  const innerW = groupW * 0.72;
  const barW = series.length > 0 ? innerW / series.length : 12;

  return (
    <section className="card" aria-label={title}>
      <div className="card-header-row">
        <div>
          <h3 className="section-title" style={{ marginBottom: 4 }}>
            {title}
          </h3>
          <p className="muted-text">{subtitle}</p>
        </div>
        {hovered && (
          <span className="badge badge-info mono">
            {hovered.ser} | {hovered.cat}: {(hovered.val * 100).toFixed(2)}%
          </span>
        )}
      </div>

      {categories.length === 0 || series.length === 0 ? (
        <p className="muted-text">N/A</p>
      ) : (
        <>
          <div className="btn-row" style={{ gap: 12 }}>
            {series.map((s) => (
              <span
                key={s.name}
                style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12 }}
              >
                <span
                  aria-hidden="true"
                  style={{ width: 10, height: 10, borderRadius: 2, background: s.color }}
                />
                {s.name}
              </span>
            ))}
          </div>

          <svg
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label={`${title} grouped bar chart`}
            style={{ width: "100%", height: "auto", display: "block" }}
          >
            <title>{title}</title>
            {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
              const y = padT + plotH * (1 - tick);
              return (
                <g key={tick}>
                  <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#27272a" strokeWidth="1" />
                  <text
                    x={padL - 8}
                    y={y + 4}
                    textAnchor="end"
                    fill="#a1a1aa"
                    fontSize="11"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {Math.round(tick * 100)}%
                  </text>
                </g>
              );
            })}
            <text
              x={12}
              y={padT + plotH / 2}
              transform={`rotate(-90 12 ${padT + plotH / 2})`}
              textAnchor="middle"
              fill="#a1a1aa"
              fontSize="11"
            >
              {yLabel}
            </text>

            {categories.map((cat, cIdx) => {
              const gx = padL + cIdx * groupW + (groupW - innerW) / 2;
              return (
                <g key={cat}>
                  {series.map((ser, sIdx) => {
                    const val = Math.max(0, Math.min(1, ser.values[cIdx] ?? 0));
                    const bh = val * plotH;
                    const bx = gx + sIdx * barW + 1;
                    const by = padT + plotH - bh;
                    return (
                      <rect
                        key={ser.name}
                        x={bx}
                        y={by}
                        width={Math.max(4, barW - 2)}
                        height={bh}
                        rx={3}
                        fill={ser.color}
                        tabIndex={0}
                        aria-label={`${ser.name} — ${cat}: ${(val * 100).toFixed(2)}%`}
                        style={{ cursor: "pointer" }}
                        onMouseEnter={() => setHovered({ cat, ser: ser.name, val })}
                        onMouseLeave={() => setHovered(null)}
                        onFocus={() => setHovered({ cat, ser: ser.name, val })}
                        onBlur={() => setHovered(null)}
                      >
                        <title>{`${ser.name} — ${cat}: ${(val * 100).toFixed(2)}%`}</title>
                      </rect>
                    );
                  })}
                  <text
                    x={padL + cIdx * groupW + groupW / 2}
                    y={height - 10}
                    textAnchor="middle"
                    fill="#fafafa"
                    fontSize="12"
                    fontWeight="600"
                  >
                    {cat}
                  </text>
                </g>
              );
            })}
          </svg>
        </>
      )}
    </section>
  );
}
