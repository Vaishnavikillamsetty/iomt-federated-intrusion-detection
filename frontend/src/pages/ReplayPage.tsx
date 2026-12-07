import { useCallback, useEffect, useRef, useState } from "react";
import { Play, RefreshCw, Square } from "lucide-react";
import {
  apiClient,
  ApiError,
  SOURCE_INPUT_MODE_MAP,
  validateReplayStartInput,
} from "../api/client";
import type {
  AlertItem,
  ModelId,
  PredictionEventItem,
  ReplayStatusResponse,
  SourceDataset,
} from "../api/types";
import { DonutChart } from "../components/charts/DonutChart";
import { LineChart } from "../components/charts/LineChart";
import { ErrorBanner } from "../components/ErrorBanner";
import { MetricComparisonChart } from "../components/MetricComparisonChart";
import { ScopeBanner } from "../components/ScopeBanner";

const STATUS_BADGE_MAP: Record<string, string> = {
  stopped: "badge-neutral",
  running: "badge-info",
  stopping: "badge-warn",
  completed: "badge-normal",
  error: "badge-attack",
};

export function ReplayPage() {
  const [modelId, setModelId] = useState<ModelId>("federated_iid");
  const [sourceDataset, setSourceDataset] = useState<SourceDataset>("wustl_processed_test");
  const [batchSize, setBatchSize] = useState<number>(25);
  const [intervalMs, setIntervalMs] = useState<number>(250);
  const [maxRecords, setMaxRecords] = useState<string>("50");

  const [statusData, setStatusData] = useState<ReplayStatusResponse | null>(null);
  const [events, setEvents] = useState<PredictionEventItem[]>([]);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [loadingInitial, setLoadingInitial] = useState(true);
  const [actionLoading, setActionLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const prevActiveRef = useRef<boolean>(false);
  const pollControllerRef = useRef<AbortController | null>(null);

  const fetchSnapshot = useCallback(async (signal?: AbortSignal) => {
    const [st, ev, al] = await Promise.all([
      apiClient.getReplayStatus(signal),
      apiClient.getReplayEvents(50, signal),
      apiClient.getReplayAlerts(50, signal),
    ]);
    setStatusData(st);
    setEvents(ev.events);
    setAlerts(al.alerts);
    return st;
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setLoadingInitial(true);
    fetchSnapshot(controller.signal)
      .then((st) => {
        prevActiveRef.current = st.status === "running" || st.status === "stopping";
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setError(err instanceof ApiError ? err.detailText : "Failed to load replay status.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingInitial(false);
      });

    return () => controller.abort();
  }, [fetchSnapshot]);

  const currentStatus = statusData?.status;
  useEffect(() => {
    const isActive = currentStatus === "running" || currentStatus === "stopping";
    if (!isActive) {
      if (prevActiveRef.current) {
        prevActiveRef.current = false;
        const finalController = new AbortController();
        fetchSnapshot(finalController.signal).catch(() => {});
        return () => finalController.abort();
      }
      return;
    }

    prevActiveRef.current = true;
    const timer = window.setInterval(() => {
      if (pollControllerRef.current) {
        pollControllerRef.current.abort();
      }
      const ctrl = new AbortController();
      pollControllerRef.current = ctrl;
      fetchSnapshot(ctrl.signal).catch((err: unknown) => {
        if (ctrl.signal.aborted) return;
        setError(err instanceof ApiError ? err.detailText : "Replay polling error.");
      });
    }, 1000);

    return () => {
      window.clearInterval(timer);
      if (pollControllerRef.current) {
        pollControllerRef.current.abort();
        pollControllerRef.current = null;
      }
    };
  }, [currentStatus, fetchSnapshot]);

  const handleStart = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    const parsedMax = maxRecords.trim() === "" ? null : Number(maxRecords.trim());
    const payload = {
      model_id: modelId,
      source_dataset: sourceDataset,
      input_mode: SOURCE_INPUT_MODE_MAP[sourceDataset],
      batch_size: batchSize,
      interval_ms: intervalMs,
      max_records: parsedMax,
    };

    const clientErr = validateReplayStartInput(payload);
    if (clientErr) {
      setError(clientErr);
      return;
    }

    setActionLoading(true);
    try {
      const st = await apiClient.startReplay(payload);
      setStatusData(st);
      await fetchSnapshot();
    } catch (err: unknown) {
      setError(err instanceof ApiError ? err.detailText : "Failed to start replay.");
    } finally {
      setActionLoading(false);
    }
  };

  const handleStop = async () => {
    setError(null);
    setActionLoading(true);
    try {
      const st = await apiClient.stopReplay();
      setStatusData(st);
      await fetchSnapshot();
    } catch (err: unknown) {
      setError(err instanceof ApiError ? err.detailText : "Failed to stop replay.");
    } finally {
      setActionLoading(false);
    }
  };

  const isRunningOrStopping =
    statusData?.status === "running" || statusData?.status === "stopping";

  const predictedSlices =
    statusData && statusData.normal_count + statusData.attack_alert_count > 0
      ? [
          { label: "Predicted Normal", value: statusData.normal_count, color: "#4ade80" },
          { label: "Predicted Attack", value: statusData.attack_alert_count, color: "#f87171" },
        ]
      : [];

  const highSeverityCount = alerts.filter((a) => a.severity === "high").length;
  const medSeverityCount = alerts.filter((a) => a.severity === "medium").length;
  const maxSev = Math.max(1, highSeverityCount, medSeverityCount);
  const severityItems =
    alerts.length > 0
      ? [
          {
            label: "High Severity (>=0.85)",
            value: highSeverityCount,
            displayValue: String(highSeverityCount),
            color: "#f87171",
          },
          {
            label: "Medium Severity (<0.85)",
            value: medSeverityCount,
            displayValue: String(medSeverityCount),
            color: "#fbbf24",
          },
        ]
      : [];

  const timelinePoints = [...events]
    .reverse()
    .map((ev) => ({
      xLabel: `#${ev.record_index}`,
      yValue: ev.attack_probability * 100,
    }));

  return (
    <>
      <ScopeBanner
        text={
          statusData?.simulation_note ??
          "Simulated replay of recorded WUSTL-EHMS-2020 dataset traffic, NOT live medical-device network capture. Timestamps use the replay application clock."
        }
      />

      {error && <ErrorBanner title="Replay Error" message={error} />}

      {statusData?.termination_pending && (
        <div className="banner banner-warn" role="status" aria-live="polite">
          <span>
            Stop requested: worker termination is pending while the active batch completes.
          </span>
        </div>
      )}

      <section className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <h2 className="section-title" style={{ margin: 0 }}>
            Recorded Traffic Replay Controls
          </h2>
          <span
            className={`badge ${STATUS_BADGE_MAP[statusData?.status ?? "stopped"] ?? "badge-neutral"}`}
            aria-live="polite"
          >
            Status: {statusData?.status ?? (loadingInitial ? "loading" : "N/A")}
          </span>
        </div>

        <form onSubmit={handleStart}>
          <div className="form-grid" style={{ marginBottom: 14 }}>
            <div className="field">
              <label htmlFor="replay-model">Authoritative Model</label>
              <select
                id="replay-model"
                value={modelId}
                disabled={isRunningOrStopping || actionLoading}
                onChange={(e) => setModelId(e.target.value as ModelId)}
              >
                <option value="centralized_baseline">centralized_baseline</option>
                <option value="federated_iid">federated_iid</option>
                <option value="federated_non_iid">federated_non_iid</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="replay-source">Recorded Dataset Source</label>
              <select
                id="replay-source"
                value={sourceDataset}
                disabled={isRunningOrStopping || actionLoading}
                onChange={(e) => setSourceDataset(e.target.value as SourceDataset)}
              >
                <option value="wustl_processed_test">
                  wustl_processed_test (prescaled_processed)
                </option>
                <option value="wustl_raw">wustl_raw (raw_wustl)</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="replay-batch">Batch Size (1–100)</label>
              <input
                id="replay-batch"
                type="number"
                min={1}
                max={100}
                value={batchSize}
                disabled={isRunningOrStopping || actionLoading}
                onChange={(e) => setBatchSize(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label htmlFor="replay-interval">Interval ms (0–10000)</label>
              <input
                id="replay-interval"
                type="number"
                min={0}
                max={10000}
                value={intervalMs}
                disabled={isRunningOrStopping || actionLoading}
                onChange={(e) => setIntervalMs(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label htmlFor="replay-max">Max Records (optional)</label>
              <input
                id="replay-max"
                type="number"
                min={1}
                placeholder="e.g. 50"
                value={maxRecords}
                disabled={isRunningOrStopping || actionLoading}
                onChange={(e) => setMaxRecords(e.target.value)}
              />
            </div>
          </div>

          <div className="btn-row">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={isRunningOrStopping || actionLoading}
            >
              <Play size={16} aria-hidden="true" />
              Start Replay
            </button>
            <button
              type="button"
              className="btn btn-danger"
              disabled={!isRunningOrStopping || actionLoading}
              onClick={handleStop}
            >
              <Square size={16} aria-hidden="true" />
              Stop Replay
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={actionLoading}
              onClick={() => fetchSnapshot().catch(() => {})}
            >
              <RefreshCw size={16} aria-hidden="true" />
              Refresh
            </button>
          </div>
        </form>
      </section>

      <div className="grid-kpi" aria-live="polite">
        <div className="card">
          <p className="kpi-label">Processed Records</p>
          <p className="kpi-value mono">{statusData?.processed_count ?? "N/A"}</p>
          <p className="muted-text">Successfully scored operational records</p>
        </div>
        <div className="card">
          <p className="kpi-label">Predicted Normal</p>
          <p className="kpi-value mono">{statusData?.normal_count ?? "N/A"}</p>
          <p className="muted-text">Model-classified normal flows</p>
        </div>
        <div className="card">
          <p className="kpi-label">Attack Alerts Generated</p>
          <p className="kpi-value mono">{statusData?.attack_alert_count ?? "N/A"}</p>
          <p className="muted-text">Model-classified attack alerts</p>
        </div>
        <div className="card">
          <p className="kpi-label">Failed Inference Batches</p>
          <p className="kpi-value mono">{statusData?.error_count ?? "N/A"}</p>
          <p className="muted-text">
            {statusData?.last_error ? `Last: ${statusData.last_error}` : "No batch errors"}
          </p>
        </div>
      </div>

      {/* Replay Visualizations */}
      <div className="grid-2">
        <DonutChart
          title="Predicted Class Distribution"
          subtitle="Operational replay classifications (normal_count vs. attack_alert_count)"
          slices={predictedSlices}
          centerLabel="Scored"
        />

        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <MetricComparisonChart
            title="Buffered Alert Severity Breakdown"
            subtitle="Severity of generated binary attack alerts (attack-category labels unavailable)"
            items={severityItems}
            maxValue={maxSev}
          />
          <div className="banner banner-info" role="note">
            <span>
              Binary detectors do not output attack subcategories (Spoofing vs. Data Alteration);
              alert severity breakdown (<span className="mono">high</span> /{" "}
              <span className="mono">medium</span>) is shown from actual buffered alerts.
            </span>
          </div>
        </div>
      </div>

      <LineChart
        title="Sequential Replay Attack Probability Timeline"
        subtitle="Buffered sequential record_index vs. predicted attack probability (%)"
        points={timelinePoints}
        color="#22d3ee"
        unit="%"
        minY={0}
        maxY={100}
        emptyMessage="Start a replay session to observe sequential prediction probabilities."
      />

      {/* Separate Optional Post-Hoc Ground-Truth Evaluation Card */}
      <section className="card">
        <h2 className="section-title">Optional Ground-Truth Evaluation (Separate from Alerts)</h2>
        <p className="muted-text">
          Ground-truth labels are stripped prior to inference and never trigger or suppress alerts.
        </p>
        {statusData?.evaluation_summary ? (
          <div className="grid-kpi">
            <div>
              <p className="kpi-label">Evaluated Records</p>
              <p className="kpi-value mono">{statusData.evaluation_summary.evaluated_records}</p>
            </div>
            <div>
              <p className="kpi-label">True Pos / False Pos</p>
              <p className="kpi-value mono">
                {statusData.evaluation_summary.true_positive} /{" "}
                {statusData.evaluation_summary.false_positive}
              </p>
            </div>
            <div>
              <p className="kpi-label">True Neg / False Neg</p>
              <p className="kpi-value mono">
                {statusData.evaluation_summary.true_negative} /{" "}
                {statusData.evaluation_summary.false_negative}
              </p>
            </div>
            <div>
              <p className="kpi-label">Timestamp Source</p>
              <p className="mono">{statusData.timestamp_source}</p>
            </div>
          </div>
        ) : (
          <p className="muted-text">N/A (no evaluation summary recorded yet)</p>
        )}
      </section>

      <section className="card">
        <h2 className="section-title">Recent Attack Alerts ({alerts.length})</h2>
        {alerts.length === 0 ? (
          <p className="muted-text">No attack alerts generated in the current replay buffer.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Alert ID</th>
                  <th scope="col">Batch ID</th>
                  <th scope="col">Index</th>
                  <th scope="col">Severity</th>
                  <th scope="col">Attack Prob</th>
                  <th scope="col">Timestamp (Batch / App Clock)</th>
                  <th scope="col">Latency (Batch Amortized)</th>
                </tr>
              </thead>
              <tbody>
                {alerts.map((a) => (
                  <tr key={a.alert_id}>
                    <td className="mono">{a.alert_id.slice(0, 8)}</td>
                    <td className="mono">{a.batch_id.slice(0, 8)}</td>
                    <td className="mono">{a.record_index}</td>
                    <td>
                      <span
                        className={`badge ${a.severity === "high" ? "badge-attack" : "badge-warn"}`}
                      >
                        {a.severity}
                      </span>
                    </td>
                    <td className="mono">{a.attack_probability.toFixed(4)}</td>
                    <td className="mono">{a.timestamp}</td>
                    <td className="mono">{a.inference_latency_ms.toFixed(3)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="card">
        <h2 className="section-title">Recent Prediction Events ({events.length})</h2>
        {events.length === 0 ? (
          <p className="muted-text">No prediction events buffered yet.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Event ID</th>
                  <th scope="col">Batch ID</th>
                  <th scope="col">Index</th>
                  <th scope="col">Prediction</th>
                  <th scope="col">Attack Prob</th>
                  <th scope="col">Timestamp (Batch / App Clock)</th>
                  <th scope="col">Latency (Batch Amortized)</th>
                </tr>
              </thead>
              <tbody>
                {events.map((ev) => (
                  <tr key={ev.event_id}>
                    <td className="mono">{ev.event_id.slice(0, 8)}</td>
                    <td className="mono">{ev.batch_id.slice(0, 8)}</td>
                    <td className="mono">{ev.record_index}</td>
                    <td>
                      <span
                        className={`badge ${
                          ev.predicted_label === 1 ? "badge-attack" : "badge-normal"
                        }`}
                      >
                        {ev.prediction}
                      </span>
                    </td>
                    <td className="mono">{ev.attack_probability.toFixed(4)}</td>
                    <td className="mono">{ev.timestamp}</td>
                    <td className="mono">{ev.inference_latency_ms.toFixed(3)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
