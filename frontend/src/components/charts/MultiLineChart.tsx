/**
 * PURPOSE: Lines for values between 0% and 100%. Used for privacy levels and for processor and memory.
 * HOW:     x() and y() turn a value into a pixel position. Invisible rectangles over the chart notice the
 *          mouse and show all values at that point.
 */
import { useState } from "react";

import { percent } from "../../format";
import { useWidth } from "../../hooks/useWidth";
import { Legend } from "./ColumnChart";

export interface LineSeries {
  name: string;
  color: string;
  values: number[];
}

interface MultiLineChartProps {
  label: string;
  xLabels: string[];
  series: LineSeries[];
}

const HEIGHT = 260;
const MARGIN = { top: 12, right: 20, bottom: 30, left: 44 };

export function MultiLineChart({ label, xLabels, series }: MultiLineChartProps) {
  const { ref, width } = useWidth<HTMLDivElement>();
  const [active, setActive] = useState<number | null>(null);

  const plotWidth = width - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const step = plotWidth / Math.max(1, xLabels.length - 1);
  const x = (index: number) => MARGIN.left + index * step;
  const y = (value: number) => MARGIN.top + (1 - value) * plotHeight;

  return (
    <figure className="chart" aria-label={label}>
      <Legend series={series} />
      <div className="line-plot" ref={ref}>
        <svg width={width} height={HEIGHT} role="img" aria-label={label}>
          {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
            <g key={tick}>
              <line className="grid-line" x1={MARGIN.left} x2={width - MARGIN.right} y1={y(tick)} y2={y(tick)} />
              <text className="axis-text" x={MARGIN.left - 10} y={y(tick) + 4} textAnchor="end">
                {tick * 100}%
              </text>
            </g>
          ))}
          {active !== null && (
            <line className="crosshair" x1={x(active)} x2={x(active)} y1={MARGIN.top} y2={HEIGHT - MARGIN.bottom} />
          )}
          {xLabels.map((text, index) =>
            // With many points only the first and the last label fit.
            xLabels.length > 8 && index > 0 && index < xLabels.length - 1 ? null : (
            <text
              key={text}
              className="axis-text"
              x={x(index)}
              y={HEIGHT - 8}
              textAnchor={index === 0 ? "start" : index === xLabels.length - 1 ? "end" : "middle"}
            >
              {text}
            </text>
          ))}
          {series.map((item) => (
            <g key={item.name}>
              <polyline
                className="line"
                pathLength={1}
                style={{ stroke: item.color }}
                points={item.values.map((value, index) => `${x(index)},${y(value)}`).join(" ")}
              />
              {item.values.map((value, index) => (
                <circle
                  key={index}
                  className="line-dot"
                  cx={x(index)}
                  cy={y(value)}
                  r={active === index ? 6 : 4.5}
                  style={{ fill: item.color }}
                />
              ))}
            </g>
          ))}
          {xLabels.map((text, index) => (
            <rect
              key={text}
              x={x(index) - step / 2}
              y={0}
              width={step}
              height={HEIGHT}
              fill="transparent"
              tabIndex={0}
              aria-label={`${text}: ${series.map((item) => `${item.name} ${percent(item.values[index])}`).join(", ")}`}
              onMouseEnter={() => setActive(index)}
              onMouseLeave={() => setActive(null)}
              onFocus={() => setActive(index)}
              onBlur={() => setActive(null)}
            />
          ))}
        </svg>
        {active !== null && (
          <div
            className="tooltip tooltip-table"
            role="tooltip"
            style={{
              top: MARGIN.top + plotHeight / 2,
              ...(active < xLabels.length / 2 ? { left: x(active) + 14 } : { right: width - x(active) + 14 }),
            }}
          >
            <strong>{xLabels[active]}</strong>
            {series.map((item) => (
              <span key={item.name}>
                <i className="swatch" style={{ background: item.color }} />
                {item.name}
                <b>{percent(item.values[active])}</b>
              </span>
            ))}
          </div>
        )}
      </div>
    </figure>
  );
}
