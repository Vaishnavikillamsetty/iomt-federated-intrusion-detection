import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, ArrowUpDown, Cpu, Layers, ShieldAlert } from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import type {
  DatasetId,
  EdgeProfileResponse,
  HealthResponse,
  MetricsEfficiencyResponse,
  MetricsOverviewResponse,
  ModelsListResponse,
  MultiDatasetMetricsResponse,
} from "../api/types";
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
type EffSortKey =
  | "model"
  | "serialized_model_size_kb"
  | "model_only_memory_mb"
  | "peak_rss_mb"
  | "training_time_sec"
  | "inference_single_p50_ms"
  | "inference_batch500_p50_ms"
  | "accuracy"
  | "attack_f1"
  | "roc_auc"
  | "pr_auc";

type EffChartMetric =
  | "model_only_memory_mb"
  | "model_load_rss_delta_mb"
  | "inference_tracemalloc_peak_mb"
  | "serialized_model_size_kb"
  | "peak_rss_mb"
  | "training_time_sec"
  | "inference_single_p50_ms"
  | "inference_batch500_p50_ms"
  | "attack_f1";

const EFF_METRIC_META: Record<EffChartMetric, { label: string; unit: string; digits: number; pct?: boolean }> = {
  model_only_memory_mb: { label: "Model-Only Memory (Load ΔRSS + Infer Tracemalloc MB)", unit: "MB", digits: 3 },
  model_load_rss_delta_mb: { label: "Model Load RSS Delta (MB)", unit: "MB", digits: 3 },
  inference_tracemalloc_peak_mb: { label: "Inference Tracemalloc Peak (MB)", unit: "MB", digits: 3 },
  serialized_model_size_kb: { label: "Serialized Model Size (KB)", unit: "KB", digits: 1 },
  peak_rss_mb: { label: "Peak Process RSS RAM (MB, incl. runtime)", unit: "MB", digits: 1 },
  training_time_sec: { label: "Training Time (s)", unit: "s", digits: 3 },
  inference_single_p50_ms: { label: "Single-Record p50 Latency (ms)", unit: "ms", digits: 4 },
  inference_batch500_p50_ms: { label: "Batch-500 p50 Latency (ms)", unit: "ms", digits: 3 },
  attack_f1: { label: "Attack F1-Score (%)", unit: "%", digits: 2, pct: true },
};

function fmtMeanStd(meanVal: number | undefined, stdVal: number | undefined, digits = 2, isPct = false): string {
  if (typeof meanVal !== "number" || !Number.isFinite(meanVal)) return "N/A";
  const mult = isPct ? 100 : 1;
  const s = typeof stdVal === "number" && Number.isFinite(stdVal) ? stdVal * mult : 0;
  return `${(meanVal * mult).toFixed(digits)} ± ${s.toFixed(digits)}`;
}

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
  const [efficiencyData, setEfficiencyData] = useState<MetricsEfficiencyResponse | null>(null);
  const [effError, setEffError] = useState<string | null>(null);
  const [datasetsData, setDatasetsData] = useState<MultiDatasetMetricsResponse | null>(null);
  const [edgeData, setEdgeData] = useState<EdgeProfileResponse | null>(null);
  const [selectedDataset, setSelectedDataset] = useState<DatasetId>("wustl_ehms");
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
  const [effSort, setEffSort] = useState<{ key: EffSortKey; asc: boolean }>({
    key: "attack_f1",
    asc: false,
  });
  const [effChartMetric, setEffChartMetric] = useState<EffChartMetric>("model_only_memory_mb");

  const loadOverview = useCallback(() => {
    if (overviewCtrlRef.current) {
      overviewCtrlRef.current.abort();
    }
    const controller = new AbortController();
    overviewCtrlRef.current = controller;
    setLoading(true);
    setError(null);
    setEffError(null);

    Promise.all([
      apiClient.getModels(controller.signal),
      apiClient.getMetricsOverview(controller.signal),
      apiClient
        .getMetricsEfficiency(controller.signal)
        .then((res) => ({ ok: true as const, data: res }))
        .catch((err: unknown) => ({ ok: false as const, err })),
      apiClient
        .getMetricsDatasets(controller.signal)
        .then((res) => ({ ok: true as const, data: res }))
        .catch(() => ({ ok: false as const })),
      apiClient
        .getMetricsEdge(controller.signal)
        .then((res) => ({ ok: true as const, data: res }))
        .catch(() => ({ ok: false as const })),
    ])
      .then(([modelsRes, metricsRes, effRes, dsRes, edgeRes]) => {
        if (controller.signal.aborted) return;
        setModelsData(modelsRes);
        setMetricsData(metricsRes);
        if (effRes.ok) {
          setEfficiencyData(effRes.data);
          setEffError(null);
        } else {
          setEfficiencyData(null);
          setEffError(
            effRes.err instanceof ApiError
              ? effRes.err.detailText
              : "Efficiency benchmark metrics not available."
          );
        }
        if (dsRes.ok) {
          setDatasetsData(dsRes.data);
        } else {
          setDatasetsData(null);
        }
        if (edgeRes.ok) {
          setEdgeData(edgeRes.data);
        } else {
          setEdgeData(null);
        }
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

  const sortedEffModels = useMemo(() => {
    const rows = efficiencyData?.models ?? [];
    const { key, asc } = effSort;
    return [...rows].sort((a, b) => {
      if (key === "model") {
        return asc ? a.model.localeCompare(b.model) : b.model.localeCompare(a.model);
      }
      const va = a.metrics?.[key]?.mean ?? -Infinity;
      const vb = b.metrics?.[key]?.mean ?? -Infinity;
      return asc ? va - vb : vb - va;
    });
  }, [efficiencyData?.models, effSort]);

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

  const toggleEffSort = (key: EffSortKey) => {
    setEffSort((prev) => ({ key, asc: prev.key === key ? !prev.asc : false }));
  };

  const effMeta = EFF_METRIC_META[effChartMetric];
  const effBarItems = (efficiencyData?.models ?? []).map((entry) => {
    const rawMean = entry.metrics?.[effChartMetric]?.mean ?? 0;
    const val = effMeta.pct ? rawMean * 100 : rawMean;
    const color =
      entry.model === "LightGBM"
        ? "#22d3ee"
        : entry.model === "XGBoost"
          ? "#22c55e"
          : entry.model === "RandomForest"
            ? "#f59e0b"
            : entry.model === "ExtraTrees"
              ? "#a855f7"
              : "#94a3b8";
    return {
      label: entry.model,
      value: val,
      displayValue: `${val.toFixed(effMeta.digits)} ${effMeta.unit}`,
      color,
    };
  });
  const effMaxVal = effMeta.pct
    ? 100
    : effBarItems.reduce((m, item) => Math.max(m, item.value || 0), 0.0001);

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
          <p className="kpi-value mono">{modelsData?.models?.length ?? "N/A"} cached</p>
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
          <p className="muted-text">Non-private baseline; see Privacy tab for SecAgg + DP sweep</p>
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
              test-split counts are shown above (multi-class breakdowns are shown in Cross-Domain
              Multi-Dataset Validation below via <span className="mono">GET /metrics/datasets</span>).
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
              Phase 4 soft-voting baseline uses <strong className="mono">server_round = 1</strong>{" "}
              (<span className="mono">FedSoftVotingStrategy</span>, non-private); multi-round
              tree-by-tree histogram boosting with SecAgg + RDP-DP is evaluated on the Privacy page
              (<span className="mono">FedDPHistogramStrategy</span>).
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

      {/* Step 1: Comparative Model Efficiency Benchmark */}
      <section className="card" aria-label="Efficiency Benchmark">
        <div className="card-header-row">
          <h2 className="section-title" style={{ margin: 0 }}>
            Efficiency Benchmark (WUSTL-EHMS-2020, 5 Seeds, Mean ± Std)
          </h2>
          <div className="btn-row">
            <label htmlFor="eff-chart-metric" className="muted-text" style={{ fontSize: 11.5 }}>
              Bar Chart Metric:
            </label>
            <select
              id="eff-chart-metric"
              value={effChartMetric}
              onChange={(e) => setEffChartMetric(e.target.value as EffChartMetric)}
              style={{
                minHeight: 28,
                padding: "2px 8px",
                background: "var(--color-surface-elevated)",
                color: "var(--color-text-primary)",
                border: "1px solid var(--color-border-strong)",
                borderRadius: "var(--radius-sm)",
                fontSize: 12,
              }}
            >
              {Object.entries(EFF_METRIC_META).map(([k, info]) => (
                <option key={k} value={k}>
                  {info.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {!efficiencyData ? (
          <p className="muted-text">
            {effError ?? "Run benchmarks/model_efficiency.py to populate GET /metrics/efficiency."}
          </p>
        ) : (
          <>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th scope="col">
                      <button type="button" className="sort-btn" onClick={() => toggleEffSort("model")}>
                        Model <ArrowUpDown size={11} aria-hidden="true" />
                      </button>
                    </th>
                    <th scope="col">
                      <button
                        type="button"
                        className="sort-btn"
                        onClick={() => toggleEffSort("serialized_model_size_kb")}
                      >
                        Size (KB) <ArrowUpDown size={11} aria-hidden="true" />
                      </button>
                    </th>
                    <th scope="col">
                      <button
                        type="button"
                        className="sort-btn"
                        onClick={() => toggleEffSort("model_only_memory_mb")}
                      >
                        Model-Only Mem (MB) <ArrowUpDown size={11} aria-hidden="true" />
                      </button>
                    </th>
                    <th scope="col">
                      <button type="button" className="sort-btn" onClick={() => toggleEffSort("peak_rss_mb")}>
                        Peak RSS (MB) <ArrowUpDown size={11} aria-hidden="true" />
                      </button>
                    </th>
                    <th scope="col">
                      <button type="button" className="sort-btn" onClick={() => toggleEffSort("training_time_sec")}>
                        Fit Time (s) <ArrowUpDown size={11} aria-hidden="true" />
                      </button>
                    </th>
                    <th scope="col">
                      <button
                        type="button"
                        className="sort-btn"
                        onClick={() => toggleEffSort("inference_single_p50_ms")}
                      >
                        1-Rec p50 / p95 (ms) <ArrowUpDown size={11} aria-hidden="true" />
                      </button>
                    </th>
                    <th scope="col">
                      <button
                        type="button"
                        className="sort-btn"
                        onClick={() => toggleEffSort("inference_batch500_p50_ms")}
                      >
                        Batch-500 p50 / p95 (ms) <ArrowUpDown size={11} aria-hidden="true" />
                      </button>
                    </th>
                    <th scope="col">
                      <button type="button" className="sort-btn" onClick={() => toggleEffSort("accuracy")}>
                        Accuracy (%) <ArrowUpDown size={11} aria-hidden="true" />
                      </button>
                    </th>
                    <th scope="col">
                      <button type="button" className="sort-btn" onClick={() => toggleEffSort("attack_f1")}>
                        Attack F1 (%) <ArrowUpDown size={11} aria-hidden="true" />
                      </button>
                    </th>
                    <th scope="col">
                      <button type="button" className="sort-btn" onClick={() => toggleEffSort("roc_auc")}>
                        ROC-AUC <ArrowUpDown size={11} aria-hidden="true" />
                      </button>
                    </th>
                    <th scope="col">
                      <button type="button" className="sort-btn" onClick={() => toggleEffSort("pr_auc")}>
                        PR-AUC <ArrowUpDown size={11} aria-hidden="true" />
                      </button>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {sortedEffModels.map((entry) => {
                    const m = entry.metrics;
                    return (
                      <tr key={entry.model}>
                        <td className="mono" style={{ fontWeight: 600 }}>
                          {entry.model}
                        </td>
                        <td className="mono">
                          {fmtMeanStd(
                            m.serialized_model_size_kb?.mean,
                            m.serialized_model_size_kb?.std,
                            1
                          )}
                        </td>
                        <td className="mono">
                          <div>{fmtMeanStd(m.model_only_memory_mb?.mean, m.model_only_memory_mb?.std, 2)}</div>
                          <div className="muted-text" style={{ fontSize: 10.5 }}>
                            ΔRSS {fmtNum(m.model_load_rss_delta_mb?.mean, 2)} + TM{" "}
                            {fmtNum(m.inference_tracemalloc_peak_mb?.mean, 2)}
                          </div>
                        </td>
                        <td className="mono">
                          {fmtMeanStd(m.peak_rss_mb?.mean, m.peak_rss_mb?.std, 1)}
                        </td>
                        <td className="mono">
                          {fmtMeanStd(m.training_time_sec?.mean, m.training_time_sec?.std, 3)}
                        </td>
                        <td className="mono">
                          {fmtNum(m.inference_single_p50_ms?.mean, 4)} /{" "}
                          {fmtNum(m.inference_single_p95_ms?.mean, 4)}
                        </td>
                        <td className="mono">
                          {fmtNum(m.inference_batch500_p50_ms?.mean, 3)} /{" "}
                          {fmtNum(m.inference_batch500_p95_ms?.mean, 3)}
                        </td>
                        <td className="mono">
                          {fmtMeanStd(m.accuracy?.mean, m.accuracy?.std, 2, true)}
                        </td>
                        <td className="mono">
                          {fmtMeanStd(m.attack_f1?.mean, m.attack_f1?.std, 2, true)}
                        </td>
                        <td className="mono">
                          {fmtMeanStd(m.roc_auc?.mean, m.roc_auc?.std, 4)}
                        </td>
                        <td className="mono">
                          {fmtMeanStd(m.pr_auc?.mean, m.pr_auc?.std, 4)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <MetricComparisonChart
              title={`Efficiency Benchmark Bar Chart — ${effMeta.label}`}
              subtitle={`Source: ${efficiencyData.source_file} (${efficiencyData.measurement_methodology?.n_jobs === 1 ? "single-thread CPU n_jobs=1" : "measured subprocesses"})`}
              items={effBarItems}
              maxValue={effMaxVal}
            />

            {efficiencyData.honesty_observations?.length > 0 && (
              <div className="scope-strip" role="note">
                <ul style={{ margin: 0, paddingLeft: 18 }}>
                  {efficiencyData.honesty_observations.map((obs, idx) => (
                    <li key={idx}>{obs}</li>
                  ))}
                </ul>
              </div>
            )}
          </>
        )}
      </section>

      {/* Step 2: Cross-Domain Multi-Dataset Binary & Multi-Class Validation */}
      {Array.isArray(datasetsData?.datasets) && datasetsData.datasets.length > 0 && datasetsData.reports && (() => {
        const activeReport =
          datasetsData.reports[selectedDataset] ??
          datasetsData.reports[datasetsData.datasets[0]?.dataset_id ?? ""];
        if (!activeReport) return null;
        const binComp = activeReport.binary?.comparison ?? {};
        const multiComp = activeReport.multiclass?.comparison ?? {};
        const centMulti = multiComp.Centralized_Baseline;
        const absentFamilies = Array.isArray(activeReport.metadata?.attack_families_absent)
          ? (activeReport.metadata.attack_families_absent as string[])
          : [];
        const sessionAbl = activeReport.binary?.session_group_ablation;

        return (
          <section className="card" aria-label="Cross-Domain Multi-Dataset Validation">
            <div className="card-header-row">
              <h2 className="section-title" style={{ margin: 0 }}>
                Cross-Domain Multi-Dataset Validation (Binary &amp; Multi-Class)
              </h2>
              <div className="btn-row">
                <label htmlFor="overview-dataset-select" className="muted-text" style={{ fontSize: 11.5 }}>
                  Dataset:
                </label>
                <select
                  id="overview-dataset-select"
                  value={activeReport.dataset_id}
                  onChange={(e) => setSelectedDataset(e.target.value as DatasetId)}
                  style={{
                    minHeight: 28,
                    padding: "2px 8px",
                    background: "var(--color-surface-elevated)",
                    color: "var(--color-text-primary)",
                    border: "1px solid var(--color-border-strong)",
                    borderRadius: "var(--radius-sm)",
                    fontSize: 12,
                  }}
                >
                  {datasetsData.datasets.map((d) => (
                    <option key={d.dataset_id} value={d.dataset_id}>
                      {d.display_name} ({d.num_features} feat)
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="scope-strip" role="note" style={{ marginBottom: 10 }}>
              <span className="mono">
                <strong>{activeReport.display_name}</strong> | Features: {activeReport.num_features} | Rows:{" "}
                {activeReport.num_total_samples.toLocaleString()} | Group:{" "}
                {activeReport.group_column ?? "None"} | Split:{" "}
                {String(activeReport.split_protocol?.primary_split ?? "N/A")} (Train{" "}
                {Number(activeReport.split_protocol?.train_samples ?? 0).toLocaleString()} / Test{" "}
                {Number(activeReport.split_protocol?.test_samples ?? 0).toLocaleString()})
              </span>
            </div>

            {activeReport.dataset_id === "ciciomt2024" && activeReport.metadata?.bluetooth_present === false && (
              <div className="banner banner-warn" role="note" style={{ marginBottom: 10 }}>
                <span>
                  CICIoMT2024 currently includes WiFi and MQTT CSV subsets only; Bluetooth traffic is absent on
                  disk and excluded from claimed evaluation metrics.
                </span>
              </div>
            )}

            {absentFamilies.length > 0 && (
              <p className="muted-text" style={{ marginBottom: 8 }}>
                Attack families absent in {activeReport.display_name}:{" "}
                <span className="mono">{absentFamilies.join(", ")}</span> (not fabricated).
              </p>
            )}

            <div className="grid-2" style={{ gap: 14 }}>
              <div>
                <h3 className="section-title" style={{ marginTop: 0 }}>
                  Binary Detection (Normal vs Attack — Non-IID Dirichlet α=0.5)
                </h3>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th scope="col">Method</th>
                        <th scope="col">Accuracy</th>
                        <th scope="col">Attack F1</th>
                        <th scope="col">ROC-AUC</th>
                        <th scope="col">PR-AUC</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(
                        [
                          ["Centralized_Baseline", "Centralized"],
                          ["Federated_IID_Ensemble", "Flower IID"],
                          ["Federated_Non_IID_Ensemble", "Flower Non-IID (α=0.5)"],
                        ] as const
                      ).map(([k, label]) => {
                        const row = binComp[k];
                        return (
                          <tr key={k}>
                            <td>{label}</td>
                            <td className="mono">{fmtPct(row?.accuracy)}</td>
                            <td className="mono">{fmtPct(row?.f1_score)}</td>
                            <td className="mono">{fmtNum(row?.roc_auc, 4)}</td>
                            <td className="mono">{fmtNum(row?.pr_auc, 4)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                {sessionAbl && (
                  <div className="banner banner-warn" role="note" style={{ marginTop: 8 }}>
                    <span>
                      Group-Aware Split ({String(sessionAbl.split_type)}): Accuracy{" "}
                      {fmtPct(sessionAbl.accuracy as number)}, Attack F1{" "}
                      {fmtPct(sessionAbl.f1_score as number)}, ROC-AUC{" "}
                      {fmtNum(sessionAbl.roc_auc as number, 4)}.{" "}
                      {String(sessionAbl.why_lower_than_random_split ?? "")}
                    </span>
                  </div>
                )}
              </div>

              <div>
                <h3 className="section-title" style={{ marginTop: 0 }}>
                  Multi-Class Real Attack Classification ({Object.keys(activeReport.class_mapping?.multiclass ?? {}).length} Classes)
                </h3>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th scope="col">Method</th>
                        <th scope="col">Accuracy</th>
                        <th scope="col">Macro F1</th>
                        <th scope="col">Weighted F1</th>
                        <th scope="col">ROC-AUC OVR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(
                        [
                          ["Centralized_Baseline", "Centralized"],
                          ["Federated_IID_Ensemble", "Flower IID"],
                          ["Federated_Non_IID_Ensemble", "Flower Non-IID (α=0.5)"],
                        ] as const
                      ).map(([k, label]) => {
                        const row = multiComp[k];
                        return (
                          <tr key={k}>
                            <td>{label}</td>
                            <td className="mono">{fmtPct(row?.accuracy)}</td>
                            <td className="mono">{fmtPct(row?.macro_f1)}</td>
                            <td className="mono">{fmtPct(row?.weighted_f1)}</td>
                            <td className="mono">{fmtNum(row?.roc_auc_ovr_macro ?? undefined, 4)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {centMulti?.per_class_metrics && (
                  <div className="table-wrap" style={{ marginTop: 8 }}>
                    <table>
                      <thead>
                        <tr>
                          <th scope="col">Class (Centralized Test)</th>
                          <th scope="col">Precision</th>
                          <th scope="col">Recall</th>
                          <th scope="col">F1</th>
                          <th scope="col">Support</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(centMulti.per_class_metrics).map(([cname, stats]) => (
                          <tr key={cname}>
                            <td className="mono">{cname}</td>
                            <td className="mono">{fmtPct(stats.precision)}</td>
                            <td className="mono">{fmtPct(stats.recall)}</td>
                            <td className="mono">{fmtPct(stats.f1_score)}</td>
                            <td className="mono">{stats.support.toLocaleString()}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          </section>
        );
      })()}

      {/* Step 4: Constrained Edge Resource Profile */}
      {edgeData && Array.isArray(edgeData.models) && edgeData.models.length > 0 && (
        <section className="card" aria-label="Constrained Edge Resource Profile">
          <div className="card-header-row">
            <h2 className="section-title" style={{ margin: 0 }}>
              {edgeData.benchmark_name}
            </h2>
            <span className="muted-text mono">
              Method: {edgeData.execution_environment?.profiling_method ?? "N/A"}
            </span>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Privacy</th>
                  <th scope="col">Artifact Size (KB)</th>
                  <th scope="col">Model-Only Mem (MB)</th>
                  <th scope="col">Peak RSS / Budget</th>
                  <th scope="col">1-Rec p50 / p95 (ms)</th>
                  <th scope="col">Batch-500 p50 (ms)</th>
                  <th scope="col">Throughput (rec/s)</th>
                  <th scope="col">512 MB Fit</th>
                </tr>
              </thead>
              <tbody>
                {edgeData.models.map((em) => (
                  <tr key={em.model_id}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{em.display_name}</div>
                      <div className="muted-text mono" style={{ fontSize: 11 }}>
                        {em.model_id}
                      </div>
                    </td>
                    <td>
                      <span className="badge badge-info">{em.privacy_tag}</span>
                    </td>
                    <td className="mono">{fmtNum(em.model_size_kb, 1)}</td>
                    <td className="mono">
                      <div>{fmtNum(em.model_only_memory_mb, 2)}</div>
                      <div className="muted-text" style={{ fontSize: 10.5 }}>
                        ΔRSS {fmtNum(em.model_load_rss_delta_mb, 2)} + TM{" "}
                        {fmtNum(em.inference_tracemalloc_peak_mb, 2)}
                      </div>
                    </td>
                    <td className="mono">
                      {fmtNum(em.peak_rss_mb, 1)} / {fmtNum(em.memory_budget_mb, 0)} MB
                    </td>
                    <td className="mono">
                      {fmtNum(em.single_record_p50_ms, 3)} / {fmtNum(em.single_record_p95_ms, 3)}
                    </td>
                    <td className="mono">{fmtNum(em.batch500_p50_ms, 2)}</td>
                    <td className="mono">{Math.round(em.throughput_records_per_sec).toLocaleString()}</td>
                    <td>
                      <span className={`badge ${em.within_512mb_budget ? "badge-ok" : "badge-err"}`}>
                        {em.within_512mb_budget ? "PASS" : "EXCEEDS"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {edgeData.execution_environment?.honesty_note && (
            <div className="scope-strip" role="note" style={{ marginTop: 10 }}>
              <span>{edgeData.execution_environment.honesty_note}</span>
            </div>
          )}
        </section>
      )}
    </>
  );
}
