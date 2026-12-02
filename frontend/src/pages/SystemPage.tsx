import { useCallback, useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import type { SystemMonitoringResponse } from "../api/types";
import { ErrorBanner } from "../components/ErrorBanner";
import { ScopeBanner } from "../components/ScopeBanner";

export function SystemPage() {
  const [sysData, setSysData] = useState<SystemMonitoringResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadSystem = useCallback((signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    return apiClient
      .getSystemMonitoring(signal)
      .then((res) => setSysData(res))
      .catch((err: unknown) => {
        if (signal?.aborted) return;
        setError(err instanceof ApiError ? err.detailText : "Failed to fetch host metrics.");
      })
      .finally(() => {
        if (!signal?.aborted) setLoading(false);
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    loadSystem(controller.signal);
    return () => controller.abort();
  }, [loadSystem]);

  return (
    <>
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
      </div>

      <div className="grid-kpi">
        <div className="card">
          <p className="kpi-label">Host CPU Usage</p>
          <p className="kpi-value mono">
            {sysData ? `${sysData.cpu_usage_percent.toFixed(1)}%` : "N/A"}
          </p>
          <p className="muted-text">psutil host measurement</p>
        </div>
        <div className="card">
          <p className="kpi-label">Host RAM Usage</p>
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
          <p className="kpi-label">Host RAM Available</p>
          <p className="kpi-value mono">
            {sysData ? `${sysData.ram_available_mb.toFixed(0)} MB` : "N/A"}
          </p>
          <p className="muted-text">Free system memory</p>
        </div>
        <div className="card">
          <p className="kpi-label">Backend Uptime</p>
          <p className="kpi-value mono">
            {sysData ? `${sysData.backend_uptime_seconds.toFixed(1)} s` : "N/A"}
          </p>
          <p className="muted-text">Scope: {sysData?.measurement_scope ?? "N/A"}</p>
        </div>
      </div>

      <section className="card">
        <h2 className="section-title">Deployment &amp; Security Scope</h2>
        <ul style={{ margin: 0, paddingLeft: 18 }}>
          <li>
            <strong>Local Academic Demonstration:</strong> Loopback HTTP only (
            <span className="mono">http://127.0.0.1:5173</span> →{" "}
            <span className="mono">http://127.0.0.1:8000</span>). Not publicly launched.
          </li>
          <li>
            <strong>CORS Notice:</strong> Browser origin restriction is not authentication or CSRF
            protection.
          </li>
          <li>
            <strong>Production Launch Prerequisites:</strong> HTTPS/TLS termination with HSTS,
            custom domain, favicon, Privacy Policy, Terms &amp; Conditions, authentication on
            replay/predict endpoints, per-IP rate limiting, and SHA-256 model artifact verification.
          </li>
        </ul>
      </section>
    </>
  );
}
