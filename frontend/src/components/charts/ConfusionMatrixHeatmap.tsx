interface ConfusionMatrixData {
  true_negative: number;
  false_positive: number;
  false_negative: number;
  true_positive: number;
}

interface ConfusionMatrixHeatmapProps {
  title: string;
  subtitle: string;
  matrix: ConfusionMatrixData | undefined | null;
}

export function ConfusionMatrixHeatmap({
  title,
  subtitle,
  matrix,
}: ConfusionMatrixHeatmapProps) {
  if (!matrix) {
    return (
      <section className="card" aria-label={title}>
        <h3 className="section-title" style={{ marginBottom: 4 }}>{title}</h3>
        <p className="muted-text">{subtitle}</p>
        <p className="muted-text">N/A</p>
      </section>
    );
  }

  const total =
    matrix.true_negative +
    matrix.false_positive +
    matrix.false_negative +
    matrix.true_positive;

  const cellStyle = (count: number, rgb: string) => {
    const intensity = total > 0 ? Math.max(0.08, Math.min(0.22, (count / total) * 0.25 + 0.08)) : 0.08;
    return {
      background: `rgba(${rgb}, ${intensity.toFixed(2)})`,
      borderLeft: `3px solid rgb(${rgb})`,
    };
  };

  const pct = (n: number) => (total > 0 ? `${((n / total) * 100).toFixed(1)}%` : "N/A");

  return (
    <section className="card" aria-label={title}>
      <div>
        <h3 className="section-title" style={{ marginBottom: 4 }}>
          {title}
        </h3>
        <p className="muted-text">{subtitle}</p>
      </div>

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Actual \ Predicted</th>
              <th scope="col">Pred Normal (0)</th>
              <th scope="col">Pred Attack (1)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Actual Normal (0)</th>
              <td style={cellStyle(matrix.true_negative, "34, 197, 94")}>
                <span className="mono" style={{ fontWeight: 700, color: "#f8fafc" }}>
                  TN: {matrix.true_negative}
                </span>{" "}
                <span className="mono" style={{ color: "#e2e8f0" }}>({pct(matrix.true_negative)})</span>
              </td>
              <td style={cellStyle(matrix.false_positive, "245, 158, 11")}>
                <span className="mono" style={{ fontWeight: 700, color: "#f8fafc" }}>
                  FP: {matrix.false_positive}
                </span>{" "}
                <span className="mono" style={{ color: "#e2e8f0" }}>({pct(matrix.false_positive)})</span>
              </td>
            </tr>
            <tr>
              <th scope="row">Actual Attack (1)</th>
              <td style={cellStyle(matrix.false_negative, "239, 68, 68")}>
                <span className="mono" style={{ fontWeight: 700, color: "#f8fafc" }}>
                  FN: {matrix.false_negative}
                </span>{" "}
                <span className="mono" style={{ color: "#e2e8f0" }}>({pct(matrix.false_negative)})</span>
              </td>
              <td style={cellStyle(matrix.true_positive, "34, 211, 238")}>
                <span className="mono" style={{ fontWeight: 700, color: "#f8fafc" }}>
                  TP: {matrix.true_positive}
                </span>{" "}
                <span className="mono" style={{ color: "#e2e8f0" }}>({pct(matrix.true_positive)})</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  );
}
