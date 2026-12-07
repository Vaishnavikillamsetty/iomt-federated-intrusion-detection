import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, ArrowUpDown, Cpu, Layers, ShieldAlert } from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import type { HealthResponse, MetricsOverviewResponse, ModelsListResponse } from "../api/types";
import { ConfusionMatrixHeatmap } from "../components/charts/ConfusionMatrixHeatmap";
import { DonutChart } from "../components/charts/DonutChart";
import { GroupedBarChart } from "../components/charts/GroupedBarChart";
import { ErrorBanner } from "../components/ErrorBanner";
import { MetricComparisonChart } from "../components/MetricComparisonChart";
import { ScopeBanner } from "../components/ScopeBanner";

interface OverviewPageProps {
  health?: HealthResponse | null;
  healthError?: string | null;
  healthChecking?: boolean;
  onRetryHealth?: () => void;
}

type ModelSortKey =
  | "label"
  | "accuracy"
  | "precision"
  | "recall"
  | "f1_score"
  | "roc_auc"
  | "fpr"
  | "fnr"
  | "communication_kb";

type ExpSortKey = "name" | "num_features" | "accuracy" | "f1_score" | "roc_auc" | "fpr";

function fmtPct(val: number | undefined | null): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "N/A";
  return `${(val * 100).toFixed(2)}%`;
}

function fmtNum(val: number | undefined | null, digits = 4): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "N/A";
  return val.toFixed(digits);
}

export function OverviewPage({
  health = null,
  healthError = null,
  healthChecking = false,
  onRetryHealth,
}: OverviewPageProps) {
  const [modelsData, setModelsData] = useState<ModelsListResponse | null>(null);
  const [metricsData, setMetricsData] = useState<MetricsOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const overviewCtrlRef = useRef<AbortController | null>(null);

  const [modelSort, setModelSort] = useState<{ key: ModelSortKey; asc: boolean }>({
    key: "accuracy",
    asc: false,
  });
  const [expSort, setExpSort] = useState<{ key: ExpSortKey; asc: boolean }>({
    key: "f1_score",
    asc: false,
  });

  const loadOverview = useCallback(() => {
    if (overviewCtrlRef.current) {
      overviewCtrlRef.current.abort();
    }
    const controller = new AbortController();
    overviewCtrlRef.current = controller;
    setLoading(true);
    setError(null);

    Promise.all([
      apiClient.getModels(controller.signal),
      apiClient.getMetricsOverview(controller.signal),
    ])
      .then(([modelsRes, metricsRes]) => {
        if (controller.signal.aborted) return;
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
  }, []);

  useEffect(() => {
    loadOverview();
    return () => {
      if (overviewCtrlRef.current) {
        overviewCtrlRef.current.abort();
      }
    };
  }, [loadOverview]);

  useEffect(() => {
    if (health?.models_loaded && error && !loading) {
      loadOverview();
    }
  }, [health?.models_loaded, error, loading, loadOverview]);

  const comparison = metricsData?.federated_evaluation?.comparison ?? {};
  const cent = comparison.Centralized_Baseline;
  const iid = comparison.Federated_IID_Ensemble;
  const nonIid = comparison.Federated_Non_IID_Ensemble;

  const modelRows = useMemo(() => {
    const defs = [
      {
        key: "Centralized_Baseline",
        label: "Centralized Baseline (Phase 3)",
        badge: "badge-info",
        shortLabel: "Cent",
      },
      {
        key: "Federated_IID_Ensemble",
        label: "Federated IID (Phase 4)",
        badge: "badge-normal",
        shortLabel: "IID",
      },
      {
        key: "Federated_Non_IID_Ensemble",
        label: "Federated Non-IID (Phase 4)",
        badge: "badge-warn",
        shortLabel: "Non-IID",
      },
    ];
    const populated = defs.map((d) => ({ ...d, metric: comparison[d.key] }));
    const { key, asc } = modelSort;
    return [...populated].sort((a, b) => {
      if (key === "label") {
        return asc ? a.label.localeCompare(b.label) : b.label.localeCompare(a.label);
      }
      const va = a.metric?.[key] ?? -Infinity;
      const vb = b.metric?.[key] ?? -Infinity;
      return asc ? va - vb : vb - va;
    });
  }, [comparison, modelSort]);

  const sortedExps = useMemo(() => {
    const entries = Object.entries(metricsData?.comparative_experiments ?? {});
    const { key, asc } = expSort;
    return [...entries].sort(([nameA, valA], [nameB, valB]) => {
      if (key === "name") {
        return asc ? nameA.localeCompare(nameB) : nameB.localeCompare(nameA);
      }
      const va = (valA[key] as number | undefined) ?? -Infinity;
      const vb = (valB[key] as number | undefined) ?? -Infinity;
      return asc ? va - vb : vb - va;
    });
  }, [metricsData?.comparative_experiments, expSort]);

  if (loading) {
    return (
      <div className="card" role="status" aria-live="polite">
        <p className="muted-text">Loading SOC telemetry, model registry, and experiment metrics...</p>
      </div>
    );
  }

  if (error) {
    return (
      <>
        <ErrorBanner title="Overview Load Failed" message={error} />
        <div className="btn-row">
          <button
            type="button"
            className="btn btn-primary"
            disabled={healthChecking || loading}
            onClick={() => {
              onRetryHealth?.();
              loadOverview();
            }}
          >
            {healthChecking || loading ? "Retrying..." : "Retry Connection"}
          </button>
        </div>
      </>
    );
  }

  const groupedSeries = [
    ...(cent
      ? [{ name: "Centralized", color: "#22d3ee", values: [cent.accuracy, cent.precision, cent.recall, cent.f1_score] }]
      : []),
    ...(iid
      ? [{ name: "Federated IID", color: "#22c55e", values: [iid.accuracy, iid.precision, iid.recall, iid.f1_score] }]
      : []),
    ...(nonIid
      ? [{ name: "Federated Non-IID", color: "#f59e0b", values: [nonIid.accuracy, nonIid.precision, nonIid.recall, nonIid.f1_score] }]
      : []),
  ];

  const baseline = metricsData?.baseline_evaluation;
  const hasNormalReportSupport = typeof baseline?.classification_report?.Normal?.support === "number";
  const hasAttackReportSupport = typeof baseline?.classification_report?.Attack?.support === "number";
  const normalSupport = hasNormalReportSupport
    ? baseline!.classification_report!.Normal.support!
    : baseline?.confusion_matrix
      ? baseline.confusion_matrix.true_negative + baseline.confusion_matrix.false_positive
      : undefined;
  const attackSupport = hasAttackReportSupport
    ? baseline!.classification_report!.Attack.support!
    : baseline?.confusion_matrix
      ? baseline.confusion_matrix.true_positive + baseline.confusion_matrix.false_negative
      : undefined;

  const testDistSlices =
    typeof normalSupport === "number" && typeof attackSupport === "number"
      ? [
          { label: "Normal", value: normalSupport, color: "#22c55e" },
          { label: "Attack (Combined)", value: attackSupport, color: "#ef4444" },
        ]
      : [];

  const iidClients = metricsData?.federated_evaluation?.iid_full_results?.per_client_metrics;
  const nonIidClients = metricsData?.federated_evaluation?.non_iid_full_results?.per_client_metrics;
  const clientCategories = ["Accuracy", "Precision", "Recall", "Attack F1"];
  const iidClientSeries = iidClients
    ? ["0", "1", "2"]
        .filter((cid) => iidClients[cid])
        .map((cid, idx) => ({
          name: `IID Client ${cid}`,
          color: ["#22d3ee", "#2dd4bf", "#38bdf8"][idx] ?? "#22d3ee",
          values: [
            iidClients[cid].accuracy,
            iidClients[cid].precision,
            iidClients[cid].recall,
            iidClients[cid].f1_score,
          ],
        }))
    : [];

  const nonIidClientSeries = nonIidClients
    ? ["0", "1", "2"]
        .filter((cid) => nonIidClients[cid])
        .map((cid, idx) => ({
          name: `Non-IID Client ${cid}`,
          color: ["#f59e0b", "#ef4444", "#22d3ee"][idx] ?? "#f59e0b",
          values: [
            nonIidClients[cid].accuracy,
            nonIidClients[cid].precision,
            nonIidClients[cid].recall,
            nonIidClients[cid].f1_score,
          ],
        }))
    : [];

  const topFeatures = baseline?.top_10_features ?? [];
  const maxGain = topFeatures.reduce((m, item) => Math.max(m, item.importance_gain || 0), 1);
  const featureItems = topFeatures.map((f) => ({
    label: f.feature,
    value: f.importance_gain,
    displayValue: f.importance_gain.toFixed(0),
    color: "#22d3ee",
  }));

  const stage1b = metricsData?.privacy_feasibility_stage1b;
  const optionC = metricsData?.privacy_option_c_summary;

  const toggleModelSort = (key: ModelSortKey) => {
    setModelSort((prev) => ({ key, asc: prev.key === key ? !prev.asc : false }));
  };

  const toggleExpSort = (key: ExpSortKey) => {
    setExpSort((prev) => ({ key, asc: prev.key === key ? !prev.asc : false }));
  };

  return (
    <>
      <ScopeBanner />

      {/* 4-Column Enterprise KPI Strip */}
      <div className="grid-kpi">
        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">Backend Status</p>
            <Activity size={14} className="brand-accent" aria-hidden="true" />
          </div>
          <div>
            {healthError ? (
              <div className="btn-row">
                <span className="badge badge-attack">Disconnected</span>
                {onRetryHealth && (
                  <button
                    type="button"
                    className="btn btn-secondary"
                    style={{ minHeight: 24, padding: "2px 8px", fontSize: 11 }}
                    disabled={healthChecking}
                    onClick={onRetryHealth}
                  >
                    {healthChecking ? "Retrying..." : "Retry"}
                  </button>
                )}
              </div>
            ) : health?.models_loaded ? (
              <span className="badge badge-normal">Online ({health.status})</span>
            ) : (
              <span className="badge badge-warn">Initializing</span>
            )}
          </div>
          {healthError ? (
            <p className="muted-text" style={{ color: "var(--color-attack-fg)" }}>
              {healthError}
            </p>
          ) : (
            <p className="muted-text mono">
              Uptime: {health ? `${health.uptime_seconds.toFixed(1)}s` : "N/A"}
            </p>
          )}
        </div>

        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">Model Availability</p>
            <Layers size={14} className="brand-accent" aria-hidden="true" />
          </div>
          <p className="kpi-value mono">{modelsData?.models?.length ?? "N/A"} / 3</p>
          <p className="muted-text mono">
            Features: {modelsData?.feature_count ?? "N/A"} | Max Batch:{" "}
            {modelsData?.max_batch_size ?? "N/A"}
          </p>
        </div>

        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">Evaluation Sample Count</p>
            <Cpu size={14} className="brand-accent" aria-hidden="true" />
          </div>
          <p className="kpi-value mono">{baseline?.test_samples ?? "N/A"}</p>
          <p className="muted-text">Held-out test split (20% stratified)</p>
        </div>

        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">Baseline PR-AUC / Acc</p>
            <ShieldAlert size={14} style={{ color: "var(--color-warn-fg)" }} aria-hidden="true" />
          </div>
          <p className="kpi-value mono">
            {fmtNum(baseline?.pr_auc)} <span style={{ fontSize: 13, color: "var(--color-text-secondary)" }}>/ {fmtPct(baseline?.accuracy)}</span>
          </p>
          <p className="muted-text">Phase 5 noisy models excluded (No DP claim)</p>
        </div>
      </div>

      {/* Sortable Model Comparison Matrix */}
      <section className="card" aria-label="Authoritative detector comparison matrix">
        <div className="card-header-row">
          <h2 className="section-title" style={{ margin: 0 }}>
            Authoritative Model Comparison Matrix (Held-Out Test Split)
          </h2>
          <span className="muted-text mono">Phase 3 Baseline vs. Phase 4 Flower Ensembles</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">
                  <button type="button" className="sort-btn" onClick={() => toggleModelSort("label")}>
                    Architecture <ArrowUpDown size={11} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">
                  <button type="button" className="sort-btn" onClick={() => toggleModelSort("accuracy")}>
                    Accuracy <ArrowUpDown size={11} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">
                  <button type="button" className="sort-btn" onClick={() => toggleModelSort("precision")}>
                    Precision <ArrowUpDown size={11} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">
                  <button type="button" className="sort-btn" onClick={() => toggleModelSort("recall")}>
                    Recall <ArrowUpDown size={11} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">
                  <button type="button" className="sort-btn" onClick={() => toggleModelSort("f1_score")}>
                    Attack F1 <ArrowUpDown size={11} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">
                  <button type="button" className="sort-btn" onClick={() => toggleModelSort("roc_auc")}>
                    ROC-AUC <ArrowUpDown size={11} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">
                  <button type="button" className="sort-btn" onClick={() => toggleModelSort("fpr")}>
                    FPR <ArrowUpDown size={11} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">
                  <button type="button" className="sort-btn" onClick={() => toggleModelSort("fnr")}>
                    FNR <ArrowUpDown size={11} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">
                  <button type="button" className="sort-btn" onClick={() => toggleModelSort("communication_kb")}>
                    Comm <ArrowUpDown size={11} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">PR-AUC</th>
              </tr>
            </thead>
            <tbody>
              {modelRows.map((row) => {
                const m = row.metric;
                return (
                  <tr key={row.key}>
                    <td>
                      <span className={`badge ${row.badge}`}>{row.label}</span>
                    </td>
                    <td className="mono">{fmtPct(m?.accuracy)}</td>
                    <td className="mono">{fmtPct(m?.precision)}</td>
                    <td className="mono">{fmtPct(m?.recall)}</td>
                    <td className="mono">{fmtPct(m?.f1_score)}</td>
                    <td className="mono">{fmtNum(m?.roc_auc)}</td>
                    <td className="mono">{fmtPct(m?.fpr)}</td>
                    <td className="mono">{fmtPct(m?.fnr)}</td>
                    <td className="mono">{m ? `${m.communication_kb.toFixed(1)} KB` : "N/A"}</td>
                    <td className="mono">
                      {row.key === "Centralized_Baseline" ? fmtNum(baseline?.pr_auc) : "N/A"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="scope-strip" role="note">
          <span>
            ROC and Precision–Recall curve plots are unavailable because archived evaluation
            artifacts export scalar <span className="mono">roc_auc</span> and baseline{" "}
            <span className="mono">pr_auc</span> metrics without threshold coordinate arrays.
          </span>
        </div>
      </section>

      {/* Precision/Recall/F1 Grouped Bar Chart & Test-Set Class Distribution */}
      <div className="grid-2">
        <GroupedBarChart
          title="Centralized vs. Federated Performance"
          subtitle="Test-set Accuracy, Precision, Recall, and Attack F1-Score (federated_evaluation.json)"
          categories={["Accuracy", "Precision", "Recall", "Attack F1"]}
          series={groupedSeries}
        />

        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <DonutChart
            title="Test-Set Binary Class Distribution"
            subtitle="Source: baseline_evaluation.json (N=3,264 test split)"
            slices={testDistSlices}
            centerLabel="Test Flows"
          />
          <div className="scope-strip" role="note">
            <span>
              3-class breakdown (Normal vs. Spoofing vs. Data Alteration) is not exposed by{" "}
              <span className="mono">GET /metrics/overview</span>; binary Normal vs. Combined Attack
              test-split counts are shown above.
            </span>
          </div>
        </div>
      </div>

      {/* Confusion Matrix Heatmaps */}
      <section aria-label="Confusion Matrix Heatmaps">
        <h2 className="section-title">Confusion Matrix Heatmaps (Test Split N={baseline?.test_samples ?? "N/A"})</h2>
        <div className="grid-3">
          <ConfusionMatrixHeatmap
            title="Centralized Baseline"
            subtitle="baseline_evaluation.json"
            matrix={baseline?.confusion_matrix}
          />
          <ConfusionMatrixHeatmap
            title="Federated IID Ensemble"
            subtitle="federated_evaluation.json (iid_full_results)"
            matrix={metricsData?.federated_evaluation?.iid_full_results?.confusion_matrix}
          />
          <ConfusionMatrixHeatmap
            title="Federated Non-IID Ensemble"
            subtitle="federated_evaluation.json (non_iid_full_results)"
            matrix={metricsData?.federated_evaluation?.non_iid_full_results?.confusion_matrix}
          />
        </div>
      </section>

      {/* Feature Importance (Baseline Only) & Per-Client Comparisons */}
      <div className="grid-2">
        <MetricComparisonChart
          title="Top 10 Features — Baseline Only (Importance Gain)"
          subtitle="Centralized LightGBM baseline only (baseline_evaluation.json); IID/Non-IID importance not exported"
          items={featureItems}
          maxValue={maxGain}
        />

        <GroupedBarChart
          title="Federated IID Client Comparison"
          subtitle="Actual per-client test metrics (federated_evaluation.json)"
          categories={clientCategories}
          series={iidClientSeries}
        />
      </div>

      {nonIidClientSeries.length > 0 && (
        <GroupedBarChart
          title="Federated Non-IID Client Comparison"
          subtitle="Actual per-client test metrics under Non-IID partitioning (federated_evaluation.json)"
          categories={clientCategories}
          series={nonIidClientSeries}
        />
      )}

      {/* Sortable Comparative Experiments & Loaded Model Catalog */}
      <div className="grid-2">
        <section className="card">
          <h2 className="section-title">Comparative Experiments &amp; Robustness Summary</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">
                    <button type="button" className="sort-btn" onClick={() => toggleExpSort("name")}>
                      Experiment <ArrowUpDown size={11} aria-hidden="true" />
                    </button>
                  </th>
                  <th scope="col">
                    <button type="button" className="sort-btn" onClick={() => toggleExpSort("num_features")}>
                      Features <ArrowUpDown size={11} aria-hidden="true" />
                    </button>
                  </th>
                  <th scope="col">
                    <button type="button" className="sort-btn" onClick={() => toggleExpSort("accuracy")}>
                      Accuracy <ArrowUpDown size={11} aria-hidden="true" />
                    </button>
                  </th>
                  <th scope="col">
                    <button type="button" className="sort-btn" onClick={() => toggleExpSort("f1_score")}>
                      Attack F1 <ArrowUpDown size={11} aria-hidden="true" />
                    </button>
                  </th>
                  <th scope="col">
                    <button type="button" className="sort-btn" onClick={() => toggleExpSort("roc_auc")}>
                      ROC-AUC <ArrowUpDown size={11} aria-hidden="true" />
                    </button>
                  </th>
                  <th scope="col">FPR / FNR</th>
                </tr>
              </thead>
              <tbody>
                {sortedExps.map(([name, entry]) => (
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
          <h2 className="section-title">Loaded Authoritative Models (GET /models)</h2>
          <p className="muted-text">{modelsData?.excluded_experimental_note ?? "N/A"}</p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Model ID</th>
                  <th scope="col">Architecture</th>
                  <th scope="col">Threshold</th>
                  <th scope="col">Client Weights</th>
                </tr>
              </thead>
              <tbody>
                {(modelsData?.models ?? []).map((m) => (
                  <tr key={m.model_id}>
                    <td className="mono">{m.model_id}</td>
                    <td>{m.model_type}</td>
                    <td className="mono">
                      {typeof m.decision_threshold === "number" ? m.decision_threshold : "0.50 (default)"}
                    </td>
                    <td className="mono">
                      {m.client_weights
                        ? Object.entries(m.client_weights)
                            .map(([cid, w]) => `C${cid}:${w.toFixed(4)}`)
                            .join(" | ")
                        : "Centralized"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="scope-strip" role="note">
            <span>
              Federated training uses <strong className="mono">server_round = 1</strong> soft-voting
              ensemble aggregation (<span className="mono">FedSoftVotingStrategy</span>); no multi-round
              loss/accuracy convergence history exists.
            </span>
          </div>
        </section>
      </div>

      {/* Phase 5 Privacy Methodology & Option C Discontinuation */}
      <section className="card">
        <h2 className="section-title">
          Phase 5 Privacy Feasibility (Stage 1b) &amp; Option C Discontinuation
        </h2>
        <div className="grid-2">
          <div>
            <p className="muted-text" style={{ fontWeight: 600, marginBottom: 6 }}>
              Stage 1b Fixed-Topology Noise Experiment (IID Client 0, Nominal Epsilon{" "}
              {stage1b?.experiment_scope?.nominal_epsilon ?? "N/A"}, 5 Seeds)
            </p>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5 }}>
              <li>
                Mean Accuracy:{" "}
                <span className="mono">{fmtPct(stage1b?.statistical_summary?.accuracy?.mean)}</span>{" "}
                (Ref: <span className="mono">{fmtPct(stage1b?.source_client_metrics_reference?.accuracy)}</span>)
              </li>
              <li>
                Mean Attack F1:{" "}
                <span className="mono">{fmtPct(stage1b?.statistical_summary?.attack_f1?.mean)}</span>{" "}
                (Ref: <span className="mono">{fmtPct(stage1b?.source_client_metrics_reference?.attack_f1)}</span>)
              </li>
              <li>
                Mean ROC-AUC:{" "}
                <span className="mono">{fmtNum(stage1b?.statistical_summary?.roc_auc?.mean)}</span>{" "}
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
