import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Lock, Play, RefreshCw, Square } from "lucide-react";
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
import { PageGuide } from "../components/PageGuide";
import { CODE_MAP } from "../content/projectInfo";
import { useAuth } from "../context/AuthContext";

const STATUS_BADGE_MAP: Record<string, string> = {
  stopped: "badge-neutral",
  running: "badge-info",
  stopping: "badge-warn",
  completed: "badge-normal",
  error: "badge-attack",
};

export function ReplayPage() {
  const { role } = useAuth();
  const isAdmin = role === "admin";
  const isViewer = role === "viewer";
  const isAnalyst = role === "analyst";

  // Defaults: the main model of the project (federated LightGBM, SecAgg+ and DP at ε = 10),
  // streaming the raw WUSTL-EHMS-2020 recording a few records at a time until Stop is pressed.
  const [modelId, setModelId] = useState<ModelId>("wustl_ehms__fedlgbm_secagg_dp");
  const [sourceDataset, setSourceDataset] = useState<SourceDataset>("wustl_raw");
  const [batchSize, setBatchSize] = useState<string>("10");
  const [intervalMs, setIntervalMs] = useState<string>("500");
  const [maxRecords, setMaxRecords] = useState<string>("");
  const [continuous, setContinuous] = useState<boolean>(true);

  const [statusData, setStatusData] = useState<ReplayStatusResponse | null>(null);
  const [events, setEvents] = useState<PredictionEventItem[]>([]);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [loadingInitial, setLoadingInitial] = useState(true);
  const [actionLoading, setActionLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [alertSeverityFilter, setAlertSeverityFilter] = useState<"all" | "high" | "medium">("all");
  const [alertSearch, setAlertSearch] = useState("");
  const [eventClassFilter, setEventClassFilter] = useState<"all" | "Attack" | "Normal">("all");
  const [eventSearch, setEventSearch] = useState("");

  const prevActiveRef = useRef<boolean>(false);
  const pollControllerRef = useRef<AbortController | null>(null);

  const fetchSnapshot = useCallback(async (signal?: AbortSignal) => {
    const [st, ev, al] = await Promise.all([
      apiClient.getReplayStatus(signal),
      apiClient.getReplayEvents(200, signal),
      apiClient.getReplayAlerts(200, signal),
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
    }, 350);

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
    if (!isAdmin) return;
    setError(null);

    const parsedBatch = batchSize.trim() === "" ? NaN : Number(batchSize.trim());
    const parsedInterval = intervalMs.trim() === "" ? NaN : Number(intervalMs.trim());
    const parsedMax = maxRecords.trim() === "" ? null : Number(maxRecords.trim());
    const payload = {
      model_id: modelId,
      source_dataset: sourceDataset,
      input_mode: SOURCE_INPUT_MODE_MAP[sourceDataset],
      batch_size: parsedBatch,
      interval_ms: parsedInterval,
      max_records: parsedMax,
      continuous,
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
    if (!isAdmin) return;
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

  const filteredAlerts = useMemo(() => {
    const q = alertSearch.trim().toLowerCase();
    return alerts.filter((a) => {
      if (alertSeverityFilter !== "all" && a.severity !== alertSeverityFilter) return false;
      if (!q) return true;
      return (
        a.alert_id.toLowerCase().includes(q) ||
        a.batch_id.toLowerCase().includes(q) ||
        String(a.record_index).includes(q)
      );
    });
  }, [alerts, alertSeverityFilter, alertSearch]);

  const filteredEvents = useMemo(() => {
    const q = eventSearch.trim().toLowerCase();
    return events.filter((ev) => {
      if (eventClassFilter !== "all" && ev.prediction !== eventClassFilter) return false;
      if (!q) return true;
      return (
        ev.event_id.toLowerCase().includes(q) ||
        ev.batch_id.toLowerCase().includes(q) ||
        String(ev.record_index).includes(q)
      );
    });
  }, [events, eventClassFilter, eventSearch]);

  const isRunningOrStopping =
    statusData?.status === "running" || statusData?.status === "stopping";

  const controlsLocked = !isAdmin || isRunningOrStopping || actionLoading;

  const predictedSlices =
    statusData && statusData.normal_count + statusData.attack_alert_count > 0
      ? [
          { label: "Predicted Normal", value: statusData.normal_count, color: "#22c55e" },
          { label: "Predicted Attack", value: statusData.attack_alert_count, color: "#ef4444" },
        ]
      : [];

  const highSeverityCount =
    typeof statusData?.severity_breakdown?.high === "number"
      ? statusData.severity_breakdown.high
      : alerts.filter((a) => a.severity === "high").length;
  const medSeverityCount =
    typeof statusData?.severity_breakdown?.medium === "number"
      ? statusData.severity_breakdown.medium
      : alerts.filter((a) => a.severity === "medium").length;
  const totalSeverityCount = highSeverityCount + medSeverityCount;
  const maxSev = Math.max(1, highSeverityCount, medSeverityCount);
  const severityItems =
    totalSeverityCount > 0
      ? [
          {
            label: "High Severity (>=0.85)",
            value: highSeverityCount,
            displayValue: String(highSeverityCount),
            color: "#ef4444",
          },
          {
            label: "Medium Severity (<0.85)",
            value: medSeverityCount,
            displayValue: String(medSeverityCount),
            color: "#f59e0b",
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
      <PageGuide
        summary="This page shows real-time detection. It plays the recorded WUSTL-EHMS-2020 hospital traffic through the trained model a few records at a time, the way an edge gateway would receive it, and raises an alert for every record the model thinks is an attack."
        points={[
          "Press Start. Every step the backend reads the next records from the file, removes the true label, asks the model, and stores the result. The page updates about three times a second.",
          "“Keep streaming” is on by default: at the end of the file it starts again from the top, so data keeps flowing until you press Stop. Turn it off to play the file once.",
          "The default model is the main one from the abstract: federated LightGBM trained with Flower, SecAgg+ and DP (ε = 10).",
          "The true labels are only used afterwards, in the “How correct is it?” box, to count right and wrong answers. They never create or hide an alert.",
          "This is recorded traffic played back, not a live hospital network. Only the Admin role can start or stop it.",
        ]}
        code={CODE_MAP.replay}
      />

      {error && <ErrorBanner title="Replay Error" message={error} />}

      {statusData?.termination_pending && (
        <div className="banner banner-warn" role="status" aria-live="polite">
          <span>
            Stop requested: worker termination is pending while the active batch completes.
          </span>
        </div>
      )}

      {/* Horizontal Enterprise Replay Toolbar */}
      <section className="card">
        <div className="card-header-row">
          <h2 className="section-title" style={{ margin: 0 }}>
            Stream controls
          </h2>
          <div className="btn-row">
            {isViewer && (
              <span className="badge badge-neutral">
                <Lock size={11} aria-hidden="true" />
                Read-Only Auditor Mode
              </span>
            )}
            <span
              className={`badge ${STATUS_BADGE_MAP[statusData?.status ?? "stopped"] ?? "badge-neutral"}`}
              aria-live="polite"
            >
              Status: {statusData?.status ?? (loadingInitial ? "loading" : "N/A")}
            </span>
          </div>
        </div>

        <form onSubmit={handleStart}>
          <div className="toolbar-row">
            <div className="field">
              <label htmlFor="replay-model">Detection model</label>
              <select
                id="replay-model"
                value={modelId}
                disabled={controlsLocked}
                onChange={(e) => {
                  const next = e.target.value as ModelId;
                  setModelId(next);
                  // Federated LightGBM models read raw feature values, so replay the raw capture.
                  if (next.includes("fedlgbm")) setSourceDataset("wustl_raw");
                }}
              >
                <option value="wustl_ehms__fedlgbm_secagg_dp">Federated LightGBM, SecAgg+ and DP ε = 10 (main)</option>
                <option value="wustl_ehms__fedlgbm_secagg">Federated LightGBM, SecAgg+ only (no DP)</option>
                <option value="centralized_baseline">Centralized LightGBM (reference)</option>
                <option value="federated_iid">Earlier one-round voting, IID split</option>
                <option value="federated_non_iid">Earlier one-round voting, Non-IID split</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="replay-source">Traffic source</label>
              <select
                id="replay-source"
                value={sourceDataset}
                disabled={controlsLocked}
                onChange={(e) => setSourceDataset(e.target.value as SourceDataset)}
              >
                <option value="wustl_processed_test" disabled={modelId.includes("fedlgbm")}>
                  WUSTL-EHMS-2020 test part (already scaled, 3,264 rows)
                </option>
                <option value="wustl_raw">WUSTL-EHMS-2020 full recording (raw values, 16,318 rows)</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="replay-batch">Records per step (1–100)</label>
              <input
                id="replay-batch"
                type="number"
                min={1}
                max={100}
                value={batchSize}
                disabled={controlsLocked}
                onChange={(e) => setBatchSize(e.target.value)}
              />
            </div>

            <div className="field">
              <label htmlFor="replay-interval">Wait between steps (ms)</label>
              <input
                id="replay-interval"
                type="number"
                min={0}
                max={10000}
                value={intervalMs}
                disabled={controlsLocked}
                onChange={(e) => setIntervalMs(e.target.value)}
              />
            </div>

            <div className="field">
              <label htmlFor="replay-max">Stop after (records)</label>
              <input
                id="replay-max"
                type="number"
                min={1}
                placeholder="empty = never"
                value={maxRecords}
                disabled={controlsLocked}
                onChange={(e) => setMaxRecords(e.target.value)}
              />
            </div>

            <div className="field" style={{ justifyContent: "flex-end" }}>
              <label className="check-field" htmlFor="replay-continuous">
                <input
                  id="replay-continuous"
                  type="checkbox"
                  checked={continuous}
                  disabled={controlsLocked}
                  onChange={(e) => setContinuous(e.target.checked)}
                />
                Keep streaming (start again at the end)
              </label>
            </div>

            <div className="btn-row">
              {!isViewer && isAnalyst && (
                <>
                  <span className="tooltip-wrap" tabIndex={0}>
                    <button
                      type="submit"
                      className="btn btn-primary"
                      disabled
                      title="Requires Admin role"
                      aria-describedby="analyst-replay-tooltip"
                    >
                      <Play size={14} aria-hidden="true" />
                      Start Replay
                    </button>
                    <span id="analyst-replay-tooltip" role="tooltip" className="tooltip-bubble">
                      Requires Admin role
                    </span>
                  </span>
                  <span className="tooltip-wrap" tabIndex={0}>
                    <button
                      type="button"
                      className="btn btn-danger"
                      disabled
                      title="Requires Admin role"
                      aria-describedby="analyst-stop-tooltip"
                    >
                      <Square size={14} aria-hidden="true" />
                      Stop Replay
                    </button>
                    <span id="analyst-stop-tooltip" role="tooltip" className="tooltip-bubble">
                      Requires Admin role
                    </span>
                  </span>
                </>
              )}

              {isAdmin && (
                <>
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={isRunningOrStopping || actionLoading}
                  >
                    <Play size={14} aria-hidden="true" />
                    Start Replay
                  </button>
                  <button
                    type="button"
                    className="btn btn-danger"
                    disabled={!isRunningOrStopping || actionLoading}
                    onClick={handleStop}
                  >
                    <Square size={14} aria-hidden="true" />
                    Stop Replay
                  </button>
                </>
              )}

              <button
                type="button"
                className="btn btn-secondary"
                disabled={actionLoading}
                onClick={() => fetchSnapshot().catch(() => {})}
              >
                <RefreshCw size={14} aria-hidden="true" />
                Refresh
              </button>
            </div>
          </div>
        </form>
      </section>

      {/* Telemetry Strip */}
      <div className="grid-kpi" aria-live="polite">
        <div className="card">
          <p className="kpi-label">Records checked</p>
          <p className="kpi-value mono">
            {statusData?.processed_count ?? "N/A"}
            {statusData?.max_records ? (
              <span style={{ fontSize: 13, color: "var(--color-text-secondary)" }}>
                {" "}/ {statusData.max_records}
              </span>
            ) : null}
          </p>
          <p className="muted-text">
            {statusData?.max_records
              ? `Stream progress: ${Math.min(100, Math.round(((statusData.processed_count ?? 0) / statusData.max_records) * 100))}%`
              : statusData?.continuous && statusData?.status === "running"
                ? `Streaming. File played ${(statusData.passes_completed ?? 0) + 1} time(s)`
                : "Records the model has looked at"}
          </p>
        </div>
        <div className="card">
          <p className="kpi-label">Predicted normal</p>
          <p className="kpi-value mono">{statusData?.normal_count ?? "N/A"}</p>
          <p className="muted-text">Records the model let through</p>
        </div>
        <div className="card">
          <p className="kpi-label">Attack alerts</p>
          <p className="kpi-value mono">{statusData?.attack_alert_count ?? "N/A"}</p>
          <p className="muted-text mono">
            High: {highSeverityCount} | Medium: {medSeverityCount}
          </p>
        </div>
        <div className="card">
          <p className="kpi-label">Errors</p>
          <p className="kpi-value mono">{statusData?.error_count ?? "N/A"}</p>
          <p className="muted-text">
            {statusData?.last_error ? `Last: ${statusData.last_error}` : "No errors"}
          </p>
        </div>
      </div>

      {/* Chart Row: Class Distribution + Sequential Attack Probability Timeline */}
      <div className="grid-2">
        <DonutChart
          title="Normal vs. attack, so far"
          subtitle="How the model labelled every record checked in this session"
          slices={predictedSlices}
          centerLabel="Scored"
        />

        <LineChart
          title="Attack probability of the latest records"
          subtitle="Each point is one record (by its row number). Above 50% the record is flagged as an attack."
          points={timelinePoints}
          color="#22d3ee"
          unit="%"
          minY={0}
          maxY={100}
          emptyMessage="Press Start to see records arrive."
        />
      </div>

      {/* Severity Breakdown & Optional Post-Hoc Ground-Truth Summary */}
      <div className="grid-2">
        <MetricComparisonChart
          title="How sure the model is about its alerts"
          subtitle="High = attack probability 85% or more. Medium = between 50% and 85%."
          items={severityItems}
          maxValue={maxSev}
        />

        <section className="card">
          <h2 className="section-title">How correct is it? (checked against the true labels)</h2>
          <p className="muted-text">
            The file has the real answer for every record. It is removed before the model sees the record and only
            compared afterwards, here.
          </p>
          {statusData?.evaluation_summary ? (
            <div className="grid-2" style={{ gap: 10 }}>
              <div>
                <p className="kpi-label">Correct so far</p>
                <p className="kpi-value mono">
                  {statusData.evaluation_summary.evaluated_records > 0
                    ? `${(
                        ((statusData.evaluation_summary.true_positive + statusData.evaluation_summary.true_negative) /
                          statusData.evaluation_summary.evaluated_records) *
                        100
                      ).toFixed(1)}%`
                    : "N/A"}
                </p>
                <p className="muted-text">of {statusData.evaluation_summary.evaluated_records} records</p>
              </div>
              <div>
                <p className="kpi-label">Attacks caught / false alarms</p>
                <p className="kpi-value mono">
                  {statusData.evaluation_summary.true_positive} /{" "}
                  {statusData.evaluation_summary.false_positive}
                </p>
              </div>
              <div>
                <p className="kpi-label">Normal passed / attacks missed</p>
                <p className="kpi-value mono">
                  {statusData.evaluation_summary.true_negative} /{" "}
                  {statusData.evaluation_summary.false_negative}
                </p>
              </div>
              <div>
                <p className="kpi-label">Clock used</p>
                <p className="muted-text" style={{ margin: 0 }}>
                  Time when the backend checked the record (the file has no real timestamps)
                </p>
              </div>
            </div>
          ) : (
            <p className="muted-text">N/A (start the stream first)</p>
          )}
        </section>
      </div>

      {/* Filterable Recent Attack Alerts Table */}
      <section className="card">
        <div className="card-header-row">
          <h2 className="section-title" style={{ margin: 0 }}>
            Recent attack alerts ({filteredAlerts.length} / {alerts.length})
          </h2>
          <div className="btn-row">
            <select
              aria-label="Filter alerts by severity"
              value={alertSeverityFilter}
              onChange={(e) => setAlertSeverityFilter(e.target.value as "all" | "high" | "medium")}
              style={{
                minHeight: 30,
                padding: "2px 8px",
                background: "var(--color-surface-elevated)",
                color: "var(--color-text-primary)",
                border: "1px solid var(--color-border-strong)",
                borderRadius: "var(--radius-sm)",
                fontSize: 12,
              }}
            >
              <option value="all">All Severities</option>
              <option value="high">High Only</option>
              <option value="medium">Medium Only</option>
            </select>
            <input
              type="search"
              aria-label="Search alerts"
              placeholder="Filter ID / index..."
              value={alertSearch}
              onChange={(e) => setAlertSearch(e.target.value)}
              style={{
                minHeight: 30,
                padding: "2px 8px",
                background: "var(--color-surface-elevated)",
                color: "var(--color-text-primary)",
                border: "1px solid var(--color-border-strong)",
                borderRadius: "var(--radius-sm)",
                fontSize: 12,
              }}
            />
          </div>
        </div>
        {filteredAlerts.length === 0 ? (
          <p className="muted-text">No attack alerts yet.</p>
        ) : (
          <div className="table-wrap" style={{ maxHeight: 360, overflowY: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th scope="col">Alert ID</th>
                  <th scope="col">Batch ID</th>
                  <th scope="col">Row in file</th>
                  <th scope="col">Severity</th>
                  <th scope="col">Attack probability</th>
                  <th scope="col">Time checked</th>
                  <th scope="col">Latency</th>
                </tr>
              </thead>
              <tbody>
                {filteredAlerts.map((a) => (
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
                    <td className="mono">{(a.attack_probability * 100).toFixed(1)}%</td>
                    <td className="mono">{a.timestamp}</td>
                    <td className="mono">{a.inference_latency_ms.toFixed(3)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Filterable Recent Prediction Events Table */}
      <section className="card">
        <div className="card-header-row">
          <h2 className="section-title" style={{ margin: 0 }}>
            Every record checked, newest first ({filteredEvents.length} / {events.length})
          </h2>
          <div className="btn-row">
            <select
              aria-label="Filter events by predicted class"
              value={eventClassFilter}
              onChange={(e) => setEventClassFilter(e.target.value as "all" | "Attack" | "Normal")}
              style={{
                minHeight: 30,
                padding: "2px 8px",
                background: "var(--color-surface-elevated)",
                color: "var(--color-text-primary)",
                border: "1px solid var(--color-border-strong)",
                borderRadius: "var(--radius-sm)",
                fontSize: 12,
              }}
            >
              <option value="all">All Classes</option>
              <option value="Attack">Attack Only</option>
              <option value="Normal">Normal Only</option>
            </select>
            <input
              type="search"
              aria-label="Search events"
              placeholder="Filter ID / index..."
              value={eventSearch}
              onChange={(e) => setEventSearch(e.target.value)}
              style={{
                minHeight: 30,
                padding: "2px 8px",
                background: "var(--color-surface-elevated)",
                color: "var(--color-text-primary)",
                border: "1px solid var(--color-border-strong)",
                borderRadius: "var(--radius-sm)",
                fontSize: 12,
              }}
            />
          </div>
        </div>
        {filteredEvents.length === 0 ? (
          <p className="muted-text">No records checked yet.</p>
        ) : (
          <div className="table-wrap" style={{ maxHeight: 420, overflowY: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th scope="col">Event ID</th>
                  <th scope="col">Batch ID</th>
                  <th scope="col">Row in file</th>
                  <th scope="col">Prediction</th>
                  <th scope="col">Attack probability</th>
                  <th scope="col">Time checked</th>
                  <th scope="col">Latency</th>
                </tr>
              </thead>
              <tbody>
                {filteredEvents.map((ev) => (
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
                    <td className="mono">{(ev.attack_probability * 100).toFixed(1)}%</td>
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
