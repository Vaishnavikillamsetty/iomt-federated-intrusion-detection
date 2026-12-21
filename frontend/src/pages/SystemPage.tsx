import { useCallback, useEffect, useState } from "react";
import { Activity, Cpu, HardDrive, RefreshCw, Server } from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import type { HealthResponse, SystemMonitoringResponse } from "../api/types";
import { LineChart, type LinePoint } from "../components/charts/LineChart";
import { ErrorBanner } from "../components/ErrorBanner";
import { ScopeBanner } from "../components/ScopeBanner";
import { PageGuide } from "../components/PageGuide";
import { CODE_MAP } from "../content/projectInfo";

interface SystemPageProps {
  health?: HealthResponse | null;
  healthError?: string | null;
}

const MAX_HISTORY_SAMPLES = 30;

export function SystemPage({
  health: propHealth = null,
  healthError: propHealthError = null,
}: SystemPageProps) {
  const [sysData, setSysData] = useState<SystemMonitoringResponse | null>(null);
  const [healthData, setHealthData] = useState<HealthResponse | null>(propHealth);
  const [cpuHistory, setCpuHistory] = useState<LinePoint[]>([]);
  const [ramHistory, setRamHistory] = useState<LinePoint[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(propHealthError);

  const appendSample = useCallback((sysRes: SystemMonitoringResponse) => {
    const label = new Date().toLocaleTimeString([], {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    setCpuHistory((prev) => [
      ...prev.slice(-(MAX_HISTORY_SAMPLES - 1)),
      { xLabel: label, yValue: sysRes.cpu_usage_percent },
    ]);
    setRamHistory((prev) => [
      ...prev.slice(-(MAX_HISTORY_SAMPLES - 1)),
      { xLabel: label, yValue: sysRes.ram_usage_percent },
    ]);
  }, []);

  const loadSystem = useCallback(
    (signal?: AbortSignal) => {
      setLoading(true);
      setError(null);
      return Promise.all([
        apiClient.getSystemMonitoring(signal),
        apiClient.getHealth(signal),
      ])
        .then(([sysRes, healthRes]) => {
          setSysData(sysRes);
          setHealthData(healthRes);
          appendSample(sysRes);
        })
        .catch((err: unknown) => {
          if (signal?.aborted) return;
          setError(err instanceof ApiError ? err.detailText : "Failed to fetch host metrics.");
        })
        .finally(() => {
          if (!signal?.aborted) setLoading(false);
        });
    },
    [appendSample]
  );

  // Initial fetch + live session polling of real measurements (never fabricated history)
  useEffect(() => {
    const initialController = new AbortController();
    loadSystem(initialController.signal);

    let pollCtrl: AbortController | null = null;
    const timer = window.setInterval(() => {
      if (pollCtrl) pollCtrl.abort();
      pollCtrl = new AbortController();
      apiClient
        .getSystemMonitoring(pollCtrl.signal)
        .then((sysRes) => {
          setSysData(sysRes);
          setError(null);
          appendSample(sysRes);
        })
        .catch((err: unknown) => {
          if (pollCtrl?.signal.aborted) return;
          if (err instanceof DOMException && err.name === "AbortError") return;
          setError(err instanceof ApiError ? err.detailText : "Failed to poll host telemetry.");
        });
    }, 3000);

    return () => {
      initialController.abort();
      window.clearInterval(timer);
      if (pollCtrl) pollCtrl.abort();
    };
  }, [loadSystem, appendSample]);

  return (
    <>
      <PageGuide
        summary="This page checks that the backend server is healthy: which models it has loaded, and how much CPU and memory the computer running it is using. It measures the laptop or server running the backend, not the medical devices."
        points={[
          "Green “healthy” means every trained model file was found and loaded.",
          "CPU and RAM numbers are read live from the operating system every few seconds while this page is open.",
          "Only the Admin role can open this page. The login uses roles (admin, analyst, viewer) and signed tokens (JWT).",
        ]}
        code={CODE_MAP.system}
      />
      <ScopeBanner
        text={
          sysData?.note ??
          "Host / Application-Machine Telemetry (psutil): Measures the local machine running FastAPI, NOT physical IoMT medical devices or patient sensors."
        }
      />

      {error && <ErrorBanner title="System Telemetry Error" message={error} />}

      <div className="btn-row">
        <button
          type="button"
          className="btn btn-secondary"
          disabled={loading}
          onClick={() => loadSystem()}
        >
          <RefreshCw size={16} aria-hidden="true" />
          {loading ? "Refreshing..." : "Refresh Host Telemetry"}
        </button>
        <span className="muted-text mono">
          Collected real samples in session: {cpuHistory.length} / {MAX_HISTORY_SAMPLES}
        </span>
      </div>

      <section className="card">
        <div className="card-header-row">
          <h2 className="section-title" style={{ margin: 0 }}>
            <Server size={18} className="brand-accent" aria-hidden="true" />
            Backend health and loaded models
          </h2>
          {healthData?.models_loaded ? (
            <span className="badge badge-normal">
              <Activity size={12} aria-hidden="true" />
              {healthData.status}
            </span>
          ) : (
            <span className="badge badge-warn">Unavailable</span>
          )}
        </div>
        <div className="btn-row">
          {(healthData?.loaded_models ?? []).length > 0 ? (
            healthData!.loaded_models.map((mid) => (
              <span key={mid} className="badge badge-info mono">
                {mid}
              </span>
            ))
          ) : (
            <span className="muted-text">N/A</span>
          )}
        </div>
      </section>

      <div className="grid-kpi">
        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">CPU in use</p>
            <Cpu size={16} className="brand-accent" aria-hidden="true" />
          </div>
          <p className="kpi-value mono">
            {sysData ? `${sysData.cpu_usage_percent.toFixed(1)}%` : "N/A"}
          </p>
          <p className="muted-text">Of the computer running the backend</p>
        </div>

        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">Memory (RAM) in use</p>
            <HardDrive size={16} className="brand-accent" aria-hidden="true" />
          </div>
          <p className="kpi-value mono">
            {sysData ? `${sysData.ram_usage_percent.toFixed(1)}%` : "N/A"}
          </p>
          <p className="muted-text">
            {sysData
              ? `${sysData.ram_used_mb.toFixed(0)} / ${sysData.ram_total_mb.toFixed(0)} MB`
              : "N/A"}
          </p>
        </div>

        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">Memory (RAM) free</p>
            <HardDrive size={16} className="brand-accent" aria-hidden="true" />
          </div>
          <p className="kpi-value mono">
            {sysData ? `${sysData.ram_available_mb.toFixed(0)} MB` : "N/A"}
          </p>
          <p className="muted-text">Still available on this computer</p>
        </div>

        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">Backend running for</p>
            <Server size={16} className="brand-accent" aria-hidden="true" />
          </div>
          <p className="kpi-value mono">
            {sysData ? `${sysData.backend_uptime_seconds.toFixed(1)} s` : "N/A"}
          </p>
          <p className="muted-text">Scope: {sysData?.measurement_scope ?? "N/A"}</p>
        </div>
      </div>

      {/* Live-Collected Session Trend Line Charts (Real Measurements Only) */}
      <div className="grid-2">
        <LineChart
          title="Host CPU Usage Trend (%)"
          subtitle="Real psutil measurements collected while viewing this page (no invented history)"
          points={cpuHistory}
          color="#22d3ee"
          unit="%"
          minY={0}
          maxY={100}
        />
        <LineChart
          title="Host RAM Usage Trend (%)"
          subtitle="Real psutil measurements collected while viewing this page (no invented history)"
          points={ramHistory}
          color="#f59e0b"
          unit="%"
          minY={0}
          maxY={100}
        />
      </div>

      <section className="card">
        <h2 className="section-title">Security and limits</h2>
        <ul style={{ margin: 0, paddingLeft: 18 }}>
          <li>
            <strong>What is measured:</strong> CPU and memory of the computer running the backend
            (FastAPI), not the medical devices.
          </li>
          <li>
            <strong>Login and roles (JWT and RBAC):</strong> every page needs a signed login token (<span className="mono">/auth/login</span>,{" "}
            <span className="mono">/auth/me</span>). System telemetry and replay control require{" "}
            <span className="mono">admin</span>; prediction inference permits{" "}
            <span className="mono">admin</span> and <span className="mono">analyst</span>;{" "}
            <span className="mono">viewer</span> is strictly read-only.
          </li>
          <li>
            <strong>Browser check (CORS):</strong> only this website may call the backend from a browser.
            This is extra to the login, not a replacement.
          </li>
          <li>
            <strong>Before using it in a real hospital:</strong> Enforce HTTPS/TLS termination with
            HSTS, configure <span className="mono">IOMT_ENV=production</span> with a 32+ char{" "}
            <span className="mono">IOMT_JWT_SECRET</span> and{" "}
            <span className="mono">IOMT_USERS_JSON</span> (disabling demo auth), enforce per-IP
            reverse-proxy rate limits, and verify SHA-256 model artifact digests.
          </li>
        </ul>
      </section>
    </>
  );
}
