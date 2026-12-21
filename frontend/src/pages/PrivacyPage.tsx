import { useCallback, useEffect, useRef, useState } from "react";
import { Lock, Shield, ShieldCheck } from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import type { PrivacySweepResponse } from "../api/types";
import { ErrorBanner } from "../components/ErrorBanner";
import { FederatedLightGBMPanel } from "../components/FederatedLightGBMPanel";
import { MetricComparisonChart } from "../components/MetricComparisonChart";
import { ScopeBanner } from "../components/ScopeBanner";
import { LineChart } from "../components/charts/LineChart";

function fmtPctMeanStd(mean?: number, std?: number): string {
  if (typeof mean !== "number" || !Number.isFinite(mean)) return "N/A";
  const s = typeof std === "number" && Number.isFinite(std) ? std * 100 : 0;
  return `${(mean * 100).toFixed(2)}% ± ${s.toFixed(2)}%`;
}

function fmtNumMeanStd(mean?: number, std?: number): string {
  if (typeof mean !== "number" || !Number.isFinite(mean)) return "N/A";
  const s = typeof std === "number" && Number.isFinite(std) ? std : 0;
  return `${mean.toFixed(4)} ± ${s.toFixed(4)}`;
}

export function PrivacyPage() {
  const [data, setData] = useState<PrivacySweepResponse | null>(null);
  const [partitionKey, setPartitionKey] = useState<string>("federated_iid");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const ctrlRef = useRef<AbortController | null>(null);

  const loadPrivacy = useCallback(() => {
    if (ctrlRef.current) ctrlRef.current.abort();
    const ctrl = new AbortController();
    ctrlRef.current = ctrl;
    setLoading(true);
    setError(null);

    apiClient
      .getMetricsPrivacy(ctrl.signal)
      .then((res) => {
        if (ctrl.signal.aborted) return;
        setData(res);
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted) return;
        setError(err instanceof ApiError ? err.detailText : "Unable to load privacy sweep metrics.");
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
  }, []);

  useEffect(() => {
    loadPrivacy();
    return () => {
      if (ctrlRef.current) ctrlRef.current.abort();
    };
  }, [loadPrivacy]);

  if (loading) {
    return (
      <div className="card" role="status" aria-live="polite">
        <p className="muted-text">Loading SecAgg + DP Histogram GBDT epsilon sweep metrics...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <ErrorBanner title="Privacy Metrics Unavailable" message={error} />
        <div>
          <button type="button" className="btn btn-secondary" onClick={loadPrivacy}>
            Retry
          </button>
        </div>
      </div>
    );
  }

  if (!data) return null;

  const partKeys = Object.keys(data.partitions ?? {});
  const activeKey = data.partitions[partitionKey] ? partitionKey : partKeys[0] ?? "federated_iid";
  const activePart = data.partitions[activeKey];
  const sweep = activePart?.epsilon_sweep ?? [];
  const softRef = activePart?.non_private_soft_voting_baseline;

  const f1CurvePoints = sweep.map((row) => ({
    xLabel: row.epsilon_label === "inf" ? "ε = ∞" : `ε = ${row.epsilon_label}`,
    yValue: (row.metrics.attack_f1?.mean ?? 0) * 100,
  }));

  const aucCurvePoints = sweep.map((row) => ({
    xLabel: row.epsilon_label === "inf" ? "ε = ∞" : `ε = ${row.epsilon_label}`,
    yValue: (row.metrics.roc_auc?.mean ?? 0) * 100,
  }));

  const f1BarItems = [
    ...(softRef
      ? [
          {
            label: "FedSoftVoting (Non-Private)",
            value: softRef.attack_f1 * 100,
            displayValue: `${(softRef.attack_f1 * 100).toFixed(2)}%`,
            color: "#94a3b8",
          },
        ]
      : []),
    ...sweep.map((row) => ({
      label: row.epsilon_label === "inf" ? "SecAgg Hist (ε = ∞)" : `DP Hist (ε = ${row.epsilon_label})`,
      value: (row.metrics.attack_f1?.mean ?? 0) * 100,
      displayValue: `${((row.metrics.attack_f1?.mean ?? 0) * 100).toFixed(2)}%`,
      color: row.epsilon_label === "inf" ? "#22d3ee" : "#22c55e",
    })),
    ...(data.deprecated_posthoc_comparison?.attack_f1_mean
      ? [
          {
            label: "Legacy Stage 1b Leaf Noise (ε~50)",
            value: data.deprecated_posthoc_comparison.attack_f1_mean * 100,
            displayValue: `${(data.deprecated_posthoc_comparison.attack_f1_mean * 100).toFixed(2)}%`,
            color: "#ef4444",
          },
        ]
      : []),
  ];

  return (
    <>
      <FederatedLightGBMPanel />

      <ScopeBanner text="Earlier experiment: FedDPHistogramStrategy with pairwise X25519 Secure Aggregation and Opacus RDPAccountant (delta=1e-5) across epsilon in {1, 5, 10, inf} (5 seeds each). The federated LightGBM above replaces it. See GAPS.md." />

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-header-row">
          <div>
            <h2 className="section-title" style={{ margin: 0 }}>
              <ShieldCheck size={16} aria-hidden="true" />
              SecAgg + Differential Privacy Epsilon–Utility Sweep ({data.dataset})
            </h2>
            <p className="muted-text" style={{ marginTop: 4 }}>
              Protocol: {String(data.privacy_mechanism?.secagg_protocol ?? "Pairwise X25519")} | Accountant:{" "}
              {String(data.privacy_mechanism?.accountant ?? "Opacus RDPAccountant")}
            </p>
          </div>
          <div className="btn-row">
            <label htmlFor="privacy-partition-select" className="muted-text" style={{ fontSize: 11.5 }}>
              Partition:
            </label>
            <select
              id="privacy-partition-select"
              value={activeKey}
              onChange={(e) => setPartitionKey(e.target.value)}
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
              {partKeys.map((k) => (
                <option key={k} value={k}>
                  {data.partitions[k].label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid-kpi" style={{ marginTop: 12 }}>
          <div className="card">
            <p className="kpi-label">Non-Private Baseline</p>
            <p className="kpi-value mono">{softRef ? `${(softRef.attack_f1 * 100).toFixed(2)}% F1` : "N/A"}</p>
            <p className="muted-text">{softRef?.label ?? "FedSoftVoting"}</p>
          </div>
          <div className="card">
            <p className="kpi-label">Hist DP (ε = 5.0, 5 Seeds)</p>
            <p className="kpi-value mono">
              {sweep.find((s) => s.epsilon_label === "5")?.metrics?.attack_f1?.mean !== undefined
                ? `${((sweep.find((s) => s.epsilon_label === "5")?.metrics?.attack_f1?.mean ?? 0) * 100).toFixed(2)}% F1`
                : "N/A"}
            </p>
            <p className="muted-text">vs. 12.46% Stage 1b leaf noise</p>
          </div>
          <div className="card">
            <p className="kpi-label">SecAgg Mask Protocol</p>
            <p className="kpi-value mono" style={{ fontSize: 14 }}>
              X25519 + SHAKE256
            </p>
            <p className="muted-text">Additive shares mod 2^61 - 1</p>
          </div>
          <div className="card">
            <p className="kpi-label">LightGBM Export Diff</p>
            <p className="kpi-value mono">
              {sweep.length > 0
                ? Math.max(...sweep.map((s) => s.max_lgb_export_diff ?? 0)).toExponential(1)
                : "N/A"}
            </p>
            <p className="muted-text">Native Booster parity max abs error</p>
          </div>
        </div>
      </div>

      <div className="grid-2" style={{ gap: 14, marginBottom: 16 }}>
        <LineChart
          title="Privacy–Utility Curve: Attack F1 vs. Epsilon"
          subtitle={`${activePart?.label ?? activeKey} (5-seed mean across ε = 1, 5, 10, ∞)`}
          points={f1CurvePoints}
          color="#22c55e"
          unit="%"
          minY={0}
          maxY={100}
        />
        <LineChart
          title="Privacy–Utility Curve: ROC-AUC (×100%) vs. Epsilon"
          subtitle={`${activePart?.label ?? activeKey} (5-seed mean across ε = 1, 5, 10, ∞)`}
          points={aucCurvePoints}
          color="#22d3ee"
          unit="%"
          minY={40}
          maxY={100}
        />
      </div>

      <section className="card" style={{ marginBottom: 16 }} aria-label="Epsilon Sweep Results Table">
        <h3 className="section-title" style={{ marginTop: 0 }}>
          <Lock size={15} aria-hidden="true" />
          Privacy–Utility Sweep &amp; Utility Cost vs. Non-Private Baselines ({activePart?.label})
        </h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Setting</th>
                <th scope="col">Achieved (ε, δ)</th>
                <th scope="col">Noise Mult (σ/Δ₂)</th>
                <th scope="col">Accuracy</th>
                <th scope="col">Attack F1</th>
                <th scope="col">ROC-AUC</th>
                <th scope="col">F1 Drop vs Hist ε=∞</th>
                <th scope="col">F1 Drop vs SoftVoting</th>
                <th scope="col">Comm (KB)</th>
              </tr>
            </thead>
            <tbody>
              {softRef && (
                <tr>
                  <td>
                    <span className="badge badge-warn">{softRef.label}</span>
                  </td>
                  <td className="mono">{softRef.epsilon}</td>
                  <td className="mono">0.00</td>
                  <td className="mono">{`${(softRef.accuracy * 100).toFixed(2)}%`}</td>
                  <td className="mono">{`${(softRef.attack_f1 * 100).toFixed(2)}%`}</td>
                  <td className="mono">{softRef.roc_auc.toFixed(4)}</td>
                  <td className="mono">—</td>
                  <td className="mono">0.00 pp</td>
                  <td className="mono">{softRef.communication_kb.toFixed(1)}</td>
                </tr>
              )}
              {sweep.map((row) => (
                <tr key={row.epsilon_label}>
                  <td className="mono" style={{ fontWeight: 600 }}>
                    {row.epsilon_label === "inf"
                      ? "SecAgg Hist (ε = ∞)"
                      : `SecAgg + DP Hist (ε = ${row.epsilon_label})`}
                  </td>
                  <td className="mono">
                    {typeof row.achieved_epsilon === "number"
                      ? `(${row.achieved_epsilon.toFixed(3)}, 1e-5)`
                      : "∞ (SecAgg only)"}
                  </td>
                  <td className="mono">{row.noise_multiplier.toFixed(3)}</td>
                  <td className="mono">
                    {fmtPctMeanStd(row.metrics.accuracy?.mean, row.metrics.accuracy?.std)}
                  </td>
                  <td className="mono">
                    {fmtPctMeanStd(row.metrics.attack_f1?.mean, row.metrics.attack_f1?.std)}
                  </td>
                  <td className="mono">
                    {fmtNumMeanStd(row.metrics.roc_auc?.mean, row.metrics.roc_auc?.std)}
                  </td>
                  <td className="mono">
                    {`${(row.utility_cost_vs_dp_inf.attack_f1_drop * 100).toFixed(2)} pp`}
                  </td>
                  <td className="mono">
                    {`${(row.utility_cost_vs_soft_voting_non_private.attack_f1_drop * 100).toFixed(2)} pp`}
                  </td>
                  <td className="mono">{row.communication_kb.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <MetricComparisonChart
        title="Attack F1 Comparison: Non-Private SoftVoting vs. SecAgg+DP Histogram vs. Legacy Stage 1b"
        subtitle={`Source: ${data.source_file} (higher is better; legacy Stage 1b is deprecated post-hoc leaf noise)`}
        items={f1BarItems}
        maxValue={100}
      />

      {data.honesty_notes?.length > 0 && (
        <div className="banner banner-warn" role="note" style={{ marginTop: 14 }}>
          <Shield size={15} aria-hidden="true" />
          <div>
            {data.honesty_notes.map((note, idx) => (
              <p key={idx} style={{ margin: idx === 0 ? 0 : "4px 0 0" }}>
                {note}
              </p>
            ))}
          </div>
        </div>
      )}
    </>
  );
}
