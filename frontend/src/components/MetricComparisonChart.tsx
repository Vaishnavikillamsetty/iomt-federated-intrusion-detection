interface ChartSeriesItem {
  label: string;
  value: number;
  displayValue: string;
  color: string;
}

interface MetricComparisonChartProps {
  title: string;
  subtitle: string;
  items: ChartSeriesItem[];
  maxValue?: number;
}

export function MetricComparisonChart({
  title,
  subtitle,
  items,
  maxValue = 1,
}: MetricComparisonChartProps) {
  const safeMax = maxValue > 0 ? maxValue : 1;
  const barHeight = 22;
  const rowHeight = 42;
  const svgHeight = Math.max(60, items.length * rowHeight + 12);

  return (
    <section className="card" aria-label={title}>
      <div>
        <h3 className="section-title" style={{ marginBottom: 4 }}>
          {title}
        </h3>
        <p className="muted-text">{subtitle}</p>
      </div>
      {items.length === 0 ? (
        <p className="muted-text">N/A</p>
      ) : (
        <svg
          role="img"
          aria-label={`${title} bar chart`}
          viewBox={`0 0 560 ${svgHeight}`}
          style={{ width: "100%", height: "auto", display: "block" }}
        >
          <title>{title}</title>
          {items.map((item, idx) => {
            const y = idx * rowHeight + 8;
            const ratio = Math.max(0, Math.min(1, item.value / safeMax));
            const barWidth = Math.round(ratio * 260);
            return (
              <g key={item.label} transform={`translate(0, ${y})`}>
                <text
                  x={0}
                  y={16}
                  fill="#0f172a"
                  fontSize="12"
                  fontWeight="600"
                  fontFamily="Inter, sans-serif"
                >
                  {item.label}
                </text>
                <rect x={210} y={2} width={260} height={barHeight} rx={4} fill="#f1f5f9" />
                <rect x={210} y={2} width={barWidth} height={barHeight} rx={4} fill={item.color} />
                <text
                  x={480}
                  y={17}
                  fill="#0f172a"
                  fontSize="12"
                  fontWeight="600"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {item.displayValue}
                </text>
              </g>
            );
          })}
        </svg>
      )}
    </section>
  );
}
