import { useCallback, useEffect, useRef, useState } from "react";
import { Lock, Shield, ShieldCheck } from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import type { PrivacySweepResponse } from "../api/types";
import { ErrorBanner } from "../components/ErrorBanner";
import { FederatedLightGBMPanel } from "../components/FederatedLightGBMPanel";
import { MetricComparisonChart } from "../components/MetricComparisonChart";
import { PageGuide } from "../components/PageGuide";
import { CODE_MAP } from "../content/projectInfo";
import { plainLabel } from "../content/labels";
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

  const guide = (
    <PageGuide
      summary="This page shows how the model was trained with federated learning and how much privacy protection costs in accuracy. It is the evidence for the “Secure Aggregation and Differential Privacy” part of the abstract."
      points={[
        "Flower runs one server and 3 gateway clients. In every round each gateway sends a gradient histogram (a summary of its data), never the records themselves.",
        "Differential Privacy (DP): each gateway clips every record’s contribution and adds random noise before sending. ε says how strong this is: ε = 1 is very private, ε = 10 is our main setting, “No DP” means no noise.",
        "Secure Aggregation (SecAgg+): the noisy updates are masked so the server only learns their total. It cannot look at one gateway’s update.",
        "Pick a dataset and task in the box below to see the score at every privacy level.",
        "The second box is an earlier version of the same idea, written before we switched to Flower’s own SecAgg+. It is kept for comparison.",
      ]}
      code={CODE_MAP.privacy}
    />
  );

  if (loading) {
    return (
      <>
        {guide}
        <FederatedLightGBMPanel />
        <div className="card" role="status" aria-live="polite">
          <p className="muted-text">Loading the earlier privacy experiment...</p>
        </div>
      </>
    );
  }

  if (error) {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        {guide}
        <FederatedLightGBMPanel />
        <ErrorBanner title="Earlier privacy results unavailable" message={error} />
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
            label: "One-round voting (no privacy)",
            value: softRef.attack_f1 * 100,
            displayValue: `${(softRef.attack_f1 * 100).toFixed(2)}%`,
            color: "#94a3b8",
          },
        ]
      : []),
    ...sweep.map((row) => ({
      label: row.epsilon_label === "inf" ? "SecAgg only (no DP)" : `SecAgg + DP (ε = ${row.epsilon_label})`,
      value: (row.metrics.attack_f1?.mean ?? 0) * 100,
      displayValue: `${((row.metrics.attack_f1?.mean ?? 0) * 100).toFixed(2)}%`,
      color: row.epsilon_label === "inf" ? "#22d3ee" : "#22c55e",
    })),
  ];

  return (
    <>
      {guide}
      <FederatedLightGBMPanel />

      <details className="card" style={{ marginBottom: 16 }}>
        <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 15 }}>
          Earlier version: our own secure aggregation code (WUSTL-EHMS-2020 only). Click to open.
        </summary>
        <p className="muted-text" style={{ margin: "8px 0" }}>
          Before moving to Flower’s SecAgg+, the project used its own pairwise masking (X25519 keys) and the same DP
          idea, run 5 times per privacy level. The results are close to the Flower version above. Code:{" "}
          <span className="mono">federated_learning/dp_histogram_gbdt.py</span>,{" "}
          <span className="mono">federated_learning/secagg.py</span>,{" "}
          <span className="mono">federated_learning/privacy_sweep.py</span>.
        </p>
      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-header-row">
          <div>
            <h2 className="section-title" style={{ margin: 0 }}>
              <ShieldCheck size={16} aria-hidden="true" />
              Earlier SecAgg + Differential Privacy sweep ({data.dataset})
            </h2>
            <p className="muted-text" style={{ marginTop: 4 }}>
              Protocol: {String(data.privacy_mechanism?.secagg_protocol ?? "Pairwise X25519")} | Accountant:{" "}
              {String(data.privacy_mechanism?.accountant ?? "Opacus RDPAccountant")}
            </p>
          </div>
          <div className="btn-row">
            <label htmlFor="privacy-partition-select" className="muted-text" style={{ fontSize: 11.5 }}>
              Data split:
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
                  {plainLabel(data.partitions[k].label)}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid-kpi" style={{ marginTop: 12 }}>
          <div className="card">
            <p className="kpi-label">No privacy (one-round voting)</p>
            <p className="kpi-value mono">{softRef ? `${(softRef.attack_f1 * 100).toFixed(2)}% F1` : "N/A"}</p>
            <p className="muted-text">{plainLabel(softRef?.label) || "One-round voting"}</p>
          </div>
          <div className="card">
            <p className="kpi-label">SecAgg + DP, ε = 5 (5 runs)</p>
            <p className="kpi-value mono">
              {sweep.find((s) => s.epsilon_label === "5")?.metrics?.attack_f1?.mean !== undefined
                ? `${((sweep.find((s) => s.epsilon_label === "5")?.metrics?.attack_f1?.mean ?? 0) * 100).toFixed(2)}% F1`
                : "N/A"}
            </p>
            <p className="muted-text">Average of 5 runs</p>
          </div>
          <div className="card">
            <p className="kpi-label">Masking method</p>
            <p className="kpi-value mono" style={{ fontSize: 14 }}>
              X25519 + SHAKE256
            </p>
            <p className="muted-text">Pairwise keys, masks cancel out in the sum</p>
          </div>
          <div className="card">
            <p className="kpi-label">LightGBM export check</p>
            <p className="kpi-value mono">
              {sweep.length > 0
                ? Math.max(...sweep.map((s) => s.max_lgb_export_diff ?? 0)).toExponential(1)
                : "N/A"}
            </p>
            <p className="muted-text">Biggest difference after saving as a LightGBM file (0 = identical)</p>
          </div>
        </div>
      </div>

      <div className="grid-2" style={{ gap: 14, marginBottom: 16 }}>
        <LineChart
          title="Privacy–Utility Curve: Attack F1 vs. Epsilon"
          subtitle={`${plainLabel(activePart?.label) || activeKey}. Average of 5 runs at ε = 1, 5, 10 and no DP (∞)`}
          points={f1CurvePoints}
          color="#22c55e"
          unit="%"
          minY={0}
          maxY={100}
        />
        <LineChart
          title="Privacy–Utility Curve: ROC-AUC (×100%) vs. Epsilon"
          subtitle={`${plainLabel(activePart?.label) || activeKey}. Average of 5 runs`}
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
          Score at each privacy level, and how much is lost ({plainLabel(activePart?.label)})
        </h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Setting</th>
                <th scope="col">Privacy reached (ε, δ)</th>
                <th scope="col">Noise level</th>
                <th scope="col">Accuracy</th>
                <th scope="col">Attack F1</th>
                <th scope="col">ROC-AUC</th>
                <th scope="col">F1 lost vs. no DP</th>
                <th scope="col">F1 lost vs. no privacy</th>
                <th scope="col">Data sent (KB)</th>
              </tr>
            </thead>
            <tbody>
              {softRef && (
                <tr>
                  <td>
                    <span className="badge badge-warn">{plainLabel(softRef.label)}</span>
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
                      ? "SecAgg only (no DP)"
                      : `SecAgg + DP (ε = ${row.epsilon_label})`}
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
        title="Attack F1: no privacy vs. SecAgg + DP"
        subtitle={`Higher is better. Source: ${data.source_file}`}
        items={f1BarItems}
        maxValue={100}
      />

      {data.honesty_notes?.length > 0 && (
        <div className="banner banner-warn" role="note" style={{ marginTop: 14 }}>
          <Shield size={15} aria-hidden="true" />
          <div>
            {data.honesty_notes.map((note, idx) => (
              <p key={idx} style={{ margin: idx === 0 ? 0 : "4px 0 0" }}>
                {plainLabel(note)}
              </p>
            ))}
          </div>
        </div>
      )}
      </details>
    </>
  );
}
