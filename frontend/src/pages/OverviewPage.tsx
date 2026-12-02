import { useEffect, useState } from "react";
import { apiClient, ApiError } from "../api/client";
import type { MetricsOverviewResponse, ModelsListResponse } from "../api/types";
import { ErrorBanner } from "../components/ErrorBanner";
import { MetricComparisonChart } from "../components/MetricComparisonChart";
import { ScopeBanner } from "../components/ScopeBanner";

function fmtPct(val: number | undefined | null): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "N/A";
  return `${(val * 100).toFixed(2)}%`;
}

function fmtNum(val: number | undefined | null, digits = 4): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "N/A";
  return val.toFixed(digits);
}

export function OverviewPage() {
  const [modelsData, setModelsData] = useState<ModelsListResponse | null>(null);
  const [metricsData, setMetricsData] = useState<MetricsOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    Promise.all([
      apiClient.getModels(controller.signal),
      apiClient.getMetricsOverview(controller.signal),
    ])
      .then(([modelsRes, metricsRes]) => {
        setModelsData(modelsRes);
        setMetricsData(metricsRes);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setError(err instanceof ApiError ? err.detailText : "Unable to load overview metrics.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, []);

  if (loading) {
    return (
      <div className="card" role="status" aria-live="polite">
        <p className="muted-text">Loading authoritative models and archived metrics...</p>
      </div>
    );
  }

  if (error) {
    return <ErrorBanner title="Overview Load Failed" message={error} />;
  }

  const comparison = metricsData?.federated_evaluation?.comparison ?? {};
  const comparisonEntries = Object.entries(comparison);

  const accuracyChartItems = comparisonEntries.map(([name, m]) => ({
    label: name.replace(/_/g, " "),
    value: typeof m.accuracy === "number" ? m.accuracy : 0,
    displayValue: fmtPct(m.accuracy),
    color: name.includes("Centralized") ? "#0f4c81" : "#0f766e",
  }));

  const f1ChartItems = comparisonEntries.map(([name, m]) => ({
    label: name.replace(/_/g, " "),
    value: typeof m.f1_score === "number" ? m.f1_score : 0,
    displayValue: fmtPct(m.f1_score),
    color: name.includes("Centralized") ? "#0f4c81" : "#1e40af",
  }));

  const baseline = metricsData?.baseline_evaluation;
  const stage1b = metricsData?.privacy_feasibility_stage1b;
  const optionC = metricsData?.privacy_option_c_summary;
  const compExps = metricsData?.comparative_experiments ?? {};

  return (
    <>
      <ScopeBanner />

      <div className="grid-kpi">
        <div className="card">
          <p className="kpi-label">Centralized Accuracy</p>
          <p className="kpi-value mono">{fmtPct(baseline?.accuracy)}</p>
          <p className="muted-text">Test samples: {baseline?.test_samples ?? "N/A"}</p>
        </div>
        <div className="card">
          <p className="kpi-label">Federated IID Accuracy</p>
          <p className="kpi-value mono">
            {fmtPct(comparison.Federated_IID_Ensemble?.accuracy)}
          </p>
          <p className="muted-text">
            ROC-AUC: {fmtNum(comparison.Federated_IID_Ensemble?.roc_auc)}
          </p>
        </div>
        <div className="card">
          <p className="kpi-label">Federated Non-IID Accuracy</p>
          <p className="kpi-value mono">
            {fmtPct(comparison.Federated_Non_IID_Ensemble?.accuracy)}
          </p>
          <p className="muted-text">
            ROC-AUC: {fmtNum(comparison.Federated_Non_IID_Ensemble?.roc_auc)}
          </p>
        </div>
        <div className="card">
          <p className="kpi-label">Authoritative Detectors</p>
          <p className="kpi-value mono">{modelsData?.models?.length ?? "N/A"}</p>
          <p className="muted-text">Features: {modelsData?.feature_count ?? "N/A"}</p>
        </div>
      </div>

      <div className="grid-2">
        <MetricComparisonChart
          title="Test Accuracy by Authoritative Model"
          subtitle="Source: results/metrics/federated_evaluation.json"
          items={accuracyChartItems}
          maxValue={1}
        />
        <MetricComparisonChart
          title="Attack F1-Score by Authoritative Model"
          subtitle="Source: results/metrics/federated_evaluation.json"
          items={f1ChartItems}
          maxValue={1}
        />
      </div>

      <section className="card">
        <h2 className="section-title">Authoritative Production Models (GET /models)</h2>
        <p className="muted-text">{modelsData?.excluded_experimental_note ?? "N/A"}</p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Model ID</th>
                <th scope="col">Type</th>
                <th scope="col">Features</th>
                <th scope="col">Threshold</th>
                <th scope="col">Client Weights</th>
              </tr>
            </thead>
            <tbody>
              {(modelsData?.models ?? []).map((m) => (
                <tr key={m.model_id}>
                  <td className="mono">{m.model_id}</td>
                  <td>{m.model_type}</td>
                  <td className="mono">{m.num_features}</td>
                  <td className="mono">
                    {typeof m.decision_threshold === "number" ? m.decision_threshold : "N/A"}
                  </td>
                  <td className="mono">
                    {m.client_weights
                      ? Object.entries(m.client_weights)
                          .map(([cid, w]) => `C${cid}:${w.toFixed(4)}`)
                          .join(" | ")
                      : "N/A (single centralized model)"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <h2 className="section-title">Comparative Experiments &amp; Session-Group Split</h2>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Experiment</th>
                <th scope="col">Features</th>
                <th scope="col">Accuracy</th>
                <th scope="col">Attack F1</th>
                <th scope="col">ROC-AUC</th>
                <th scope="col">FPR / FNR</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(compExps).map(([name, entry]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td className="mono">{entry.num_features ?? "N/A"}</td>
                  <td className="mono">{fmtPct(entry.accuracy)}</td>
                  <td className="mono">{fmtPct(entry.f1_score)}</td>
                  <td className="mono">{fmtNum(entry.roc_auc)}</td>
                  <td className="mono">
                    {fmtPct(entry.fpr)} / {fmtPct(entry.fnr)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <h2 className="section-title">
          Phase 5 Privacy Feasibility (Stage 1b) &amp; Option C Scope Limitations
        </h2>
        <div className="grid-2">
          <div>
            <p className="muted-text" style={{ fontWeight: 600, marginBottom: 6 }}>
              Stage 1b Fixed-Topology Noise Experiment (IID Client 0, Nominal Epsilon{" "}
              {stage1b?.experiment_scope?.nominal_epsilon ?? "N/A"}, 5 Seeds)
            </p>
            <ul style={{ margin: 0, paddingLeft: 18 }}>
              <li>
                Mean Accuracy:{" "}
                <span className="mono">
                  {fmtPct(stage1b?.statistical_summary?.accuracy?.mean)}
                </span>{" "}
                (Ref: <span className="mono">{fmtPct(stage1b?.source_client_metrics_reference?.accuracy)}</span>)
              </li>
              <li>
                Mean Attack F1:{" "}
                <span className="mono">
                  {fmtPct(stage1b?.statistical_summary?.attack_f1?.mean)}
                </span>{" "}
                (Ref: <span className="mono">{fmtPct(stage1b?.source_client_metrics_reference?.attack_f1)}</span>)
              </li>
              <li>
                Mean ROC-AUC:{" "}
                <span className="mono">
                  {fmtNum(stage1b?.statistical_summary?.roc_auc?.mean)}
                </span>{" "}
                (Ref: <span className="mono">{fmtNum(stage1b?.source_client_metrics_reference?.roc_auc)}</span>)
              </li>
            </ul>
          </div>
          <div>
            <p className="muted-text" style={{ fontWeight: 600, marginBottom: 6 }}>
              Option C Status ({optionC?.status ?? "N/A"} — Tier 3 Sweep:{" "}
              {optionC?.tier3_sweep_executed ? "Executed" : "Discontinued"})
            </p>
            <p className="muted-text">{optionC?.discontinuation_rationale ?? "N/A"}</p>
          </div>
        </div>
        <div className="banner banner-warn" role="note">
          <span>
            {stage1b?.scientific_disclaimer ||
              optionC?.scientific_disclaimer ||
              "No formal end-to-end Differential Privacy guarantee is claimed."}
          </span>
        </div>
      </section>
    </>
  );
}
