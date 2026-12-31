/**
 * PURPOSE: Groups of columns for scores between 0% and 100%. Also the colour legend of all charts.
 */
import { useState } from "react";

import { percent } from "../../format";

export interface ColumnSeries {
  name: string;
  color: string;
  values: Array<number | null>;
}

interface ColumnChartProps {
  label: string;
  categories: string[];
  series: ColumnSeries[];
}

const TICKS = [1, 0.75, 0.5, 0.25, 0];

export function ColumnChart({ label, categories, series }: ColumnChartProps) {
  const [active, setActive] = useState<string | null>(null);

  return (
    <figure className="chart" aria-label={label}>
      <Legend series={series} />
      <div className="columns-plot">
        <div className="columns-grid" aria-hidden="true">
          {TICKS.map((tick) => (
            <span key={tick} style={{ bottom: `${tick * 100}%` }}>
              {tick * 100}%
            </span>
          ))}
        </div>
        <div className="columns-groups">
          {categories.map((category, group) => (
            <div key={category} className="columns-group">
              {series.map((item, index) => {
                const value = item.values[group];
                const key = `${category}-${item.name}`;
                const text = `${item.name}, ${category}: ${percent(value)}`;
                return (
                  <div
                    key={item.name}
                    className="column-slot"
                    role="img"
                    aria-label={text}
                    tabIndex={0}
                    onMouseEnter={() => setActive(key)}
                    onMouseLeave={() => setActive(null)}
                    onFocus={() => setActive(key)}
                    onBlur={() => setActive(null)}
                  >
                    <div
                      className="column"
                      style={{
                        height: `${(value ?? 0) * 100}%`,
                        background: item.color,
                        animationDelay: `${group * 60 + index * 40}ms`,
                      }}
                    >
                      <span className="column-value">{percent(value).replace("%", "")}</span>
                      {active === key && (
                        <span className="tooltip" role="tooltip">
                          <strong>{percent(value)}</strong>
                          {item.name}
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>
      <div className="columns-labels" aria-hidden="true">
        {categories.map((category) => (
          <span key={category}>{category}</span>
        ))}
      </div>
    </figure>
  );
}

export function Legend({ series }: { series: ReadonlyArray<{ name: string; color: string }> }) {
  return (
    <ul className="legend">
      {series.map((item) => (
        <li key={item.name}>
          <span className="swatch" style={{ background: item.color }} aria-hidden="true" />
          {item.name}
        </li>
      ))}
    </ul>
  );
}
