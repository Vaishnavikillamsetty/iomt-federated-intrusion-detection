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
  const barHeight = 20;
  const rowHeight = 38;
  const svgHeight = Math.max(56, items.length * rowHeight + 10);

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
            const y = idx * rowHeight + 6;
            const ratio = Math.max(0, Math.min(1, item.value / safeMax));
            const barWidth = Math.round(ratio * 250);
            return (
              <g key={item.label} transform={`translate(0, ${y})`}>
                <text
                  x={0}
                  y={15}
                  fill="#fafafa"
                  fontSize="12"
                  fontWeight="600"
                  fontFamily="Inter, sans-serif"
                >
                  {item.label}
                </text>
                <rect x={210} y={2} width={250} height={barHeight} rx={3} fill="#18181b" />
                <rect x={210} y={2} width={barWidth} height={barHeight} rx={3} fill={item.color} />
                <text
                  x={472}
                  y={16}
                  fill="#fafafa"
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
