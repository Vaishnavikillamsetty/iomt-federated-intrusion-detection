import { useState } from "react";
import { Send } from "lucide-react";
import { apiClient, ApiError, parseFeaturePayload } from "../api/client";
import type {
  BatchPredictionResponse,
  InputMode,
  ModelId,
  SinglePredictionResponse,
} from "../api/types";
import { DonutChart } from "../components/charts/DonutChart";
import { ErrorBanner } from "../components/ErrorBanner";
import { MetricComparisonChart } from "../components/MetricComparisonChart";
import { ScopeBanner } from "../components/ScopeBanner";

export function PredictPage() {
  const [modelId, setModelId] = useState<ModelId>("federated_iid");
  const [inputMode, setInputMode] = useState<InputMode>("prescaled_processed");
  const [isBatch, setIsBatch] = useState(false);
  const [rawJson, setRawJson] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [singleResult, setSingleResult] = useState<SinglePredictionResponse | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSingleResult(null);
    setBatchResult(null);

    const parsed = parseFeaturePayload(rawJson, isBatch);
    if (parsed.error || !parsed.data) {
      setError(parsed.error ?? "Invalid feature payload.");
      return;
    }

    setLoading(true);
    try {
      if (isBatch) {
        const res = await apiClient.predictBatch({
          model_id: modelId,
          input_mode: inputMode,
          features: parsed.data as Array<Record<string, unknown>>,
        });
        setBatchResult(res);
      } else {
        const res = await apiClient.predictSingle({
          model_id: modelId,
          input_mode: inputMode,
          features: parsed.data as Record<string, unknown>,
        });
        setSingleResult(res);
      }
    } catch (err: unknown) {
      setError(err instanceof ApiError ? err.detailText : "Prediction request failed.");
    } finally {
      setLoading(false);
    }
  };

  const singleProbPct = singleResult
    ? Math.max(0, Math.min(100, singleResult.attack_probability * 100))
    : 0;
  const normalProb = singleResult ? Math.max(0, 1 - singleResult.attack_probability) : 0;

  const singleDonutSlices = singleResult
    ? [
        { label: "Normal", value: normalProb, color: "#4ade80" },
        { label: "Attack", value: singleResult.attack_probability, color: "#f87171" },
      ]
    : [];

  const singleBarItems = singleResult
    ? [
        {
          label: "Normal (1 - P)",
          value: normalProb,
          displayValue: `${(normalProb * 100).toFixed(2)}%`,
          color: "#4ade80",
        },
        {
          label: "Attack (P)",
          value: singleResult.attack_probability,
          displayValue: `${(singleResult.attack_probability * 100).toFixed(2)}%`,
          color: "#f87171",
        },
      ]
    : [];

  const batchNormalCount = batchResult
    ? batchResult.predictions.filter((p) => p.predicted_label === 0).length
    : 0;
  const batchAttackCount = batchResult
    ? batchResult.predictions.filter((p) => p.predicted_label === 1).length
    : 0;
  const batchSlices = batchResult
    ? [
        { label: "Predicted Normal", value: batchNormalCount, color: "#4ade80" },
        { label: "Predicted Attack", value: batchAttackCount, color: "#f87171" },
      ]
    : [];

  return (
    <>
      <ScopeBanner text="Prediction Lab sends explicit single or batch WUSTL-EHMS-2020 feature payloads (31 features) to the FastAPI backend. Client-side checks are for usability only; backend Pydantic and PreprocessingService validation is authoritative." />

      {error && <ErrorBanner title="Prediction Validation / API Error" message={error} />}

      <section className="card">
        <h2 className="section-title">Run Inference (POST /predict or POST /predict/batch)</h2>
        <form onSubmit={handleSubmit}>
          <div className="form-grid" style={{ marginBottom: 12 }}>
            <div className="field">
              <label htmlFor="pred-model">Authoritative Model</label>
              <select
                id="pred-model"
                value={modelId}
                onChange={(e) => setModelId(e.target.value as ModelId)}
              >
                <option value="centralized_baseline">centralized_baseline</option>
                <option value="federated_iid">federated_iid</option>
                <option value="federated_non_iid">federated_non_iid</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="pred-mode">Explicit Input Mode</label>
              <select
                id="pred-mode"
                value={inputMode}
                onChange={(e) => setInputMode(e.target.value as InputMode)}
              >
                <option value="prescaled_processed">prescaled_processed</option>
                <option value="raw_wustl">raw_wustl</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="pred-type">Request Mode</label>
              <select
                id="pred-type"
                value={isBatch ? "batch" : "single"}
                onChange={(e) => setIsBatch(e.target.value === "batch")}
              >
                <option value="single">Single Record (POST /predict)</option>
                <option value="batch">Batch (POST /predict/batch, max 500)</option>
              </select>
            </div>
          </div>

          <div className="field" style={{ marginBottom: 12 }}>
            <label htmlFor="pred-json">
              {isBatch
                ? "JSON Array of Feature Objects (1–500 records)"
                : "JSON Object of 31 WUSTL Features"}
            </label>
            <textarea
              id="pred-json"
              placeholder={
                isBatch
                  ? '[{"Flgs": 0.0, "Sport": 0.1, ...}]'
                  : '{"Flgs": 0.0, "Sport": 0.1, ...}'
              }
              value={rawJson}
              onChange={(e) => setRawJson(e.target.value)}
            />
          </div>

          <button type="submit" className="btn btn-primary" disabled={loading}>
            <Send size={16} aria-hidden="true" />
            {loading ? "Scoring..." : "Submit Prediction"}
          </button>
        </form>
      </section>

      {singleResult && (
        <>
          <section className="card" aria-live="polite">
            <div className="card-header-row">
              <h2 className="section-title" style={{ margin: 0 }}>
                Single Prediction Result
              </h2>
              <span
                className={`badge ${
                  singleResult.predicted_label === 1 ? "badge-attack" : "badge-normal"
                }`}
              >
                {singleResult.prediction} (label={singleResult.predicted_label})
              </span>
            </div>

            <div className="grid-kpi">
              <div>
                <p className="kpi-label">Model Used</p>
                <p className="mono" style={{ margin: "4px 0 0", fontWeight: 600 }}>
                  {singleResult.model_id}
                </p>
              </div>
              <div>
                <p className="kpi-label">Attack Probability</p>
                <p className="kpi-value mono">{singleResult.attack_probability.toFixed(6)}</p>
              </div>
              <div>
                <p className="kpi-label">Inference Latency</p>
                <p className="kpi-value mono">{singleResult.inference_latency_ms.toFixed(3)} ms</p>
              </div>
              <div>
                <p className="kpi-label">Decision Threshold</p>
                <p className="kpi-value mono">0.50</p>
              </div>
            </div>

            <div>
              <div className="card-header-row" style={{ marginBottom: 6 }}>
                <span className="kpi-label">Attack Probability Meter</span>
                <span className="mono" style={{ fontSize: 12 }}>
                  {singleProbPct.toFixed(2)}%
                </span>
              </div>
              <div
                className="meter-track"
                role="progressbar"
                aria-label="Attack probability meter"
                aria-valuenow={Math.round(singleProbPct)}
                aria-valuemin={0}
                aria-valuemax={100}
              >
                <div
                  className="meter-fill"
                  style={{
                    width: `${singleProbPct}%`,
                    background:
                      singleResult.predicted_label === 1
                        ? "var(--color-danger)"
                        : "var(--color-normal-fg)",
                  }}
                />
              </div>
            </div>

            <div>
              <p className="kpi-label" style={{ marginBottom: 8 }}>
                Federated Client Probability Breakdown
              </p>
              {singleResult.client_probabilities ? (
                <div className="grid-3">
                  {Object.entries(singleResult.client_probabilities).map(([cid, prob]) => {
                    const pct = Math.max(0, Math.min(100, prob * 100));
                    return (
                      <div
                        key={cid}
                        style={{
                          padding: 10,
                          borderRadius: 6,
                          border: "1px solid var(--color-border)",
                          background: "var(--color-surface-elevated)",
                        }}
                      >
                        <div className="card-header-row" style={{ marginBottom: 6 }}>
                          <span style={{ fontSize: 12, fontWeight: 600 }}>Client {cid}</span>
                          <span className="mono" style={{ fontSize: 12 }}>
                            {prob.toFixed(4)}
                          </span>
                        </div>
                        <div className="meter-track">
                          <div
                            className="meter-fill"
                            style={{ width: `${pct}%`, background: "var(--color-cyan)" }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p className="muted-text">N/A (centralized single-model detector)</p>
              )}
            </div>
          </section>

          <div className="grid-2">
            <DonutChart
              title="Predicted Class Probability Distribution"
              subtitle="Binary Normal (1 - P) vs. Attack (P) probability"
              slices={singleDonutSlices}
              centerLabel="Probability"
            />
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <MetricComparisonChart
                title="Class Probability Bars"
                subtitle="Binary detector output probabilities"
                items={singleBarItems}
                maxValue={1}
              />
              <div className="banner banner-info" role="note">
                <span>
                  Per-category probabilities (Spoofing vs. Data Alteration) are unavailable because
                  the deployed LightGBM detectors perform binary classification (Normal vs. Attack).
                </span>
              </div>
            </div>
          </div>
        </>
      )}

      {batchResult && (
        <>
          <DonutChart
            title="Batch Prediction Class Distribution"
            subtitle={`Predicted Normal vs. Attack across ${batchResult.total_records} scored records`}
            slices={batchSlices}
            centerLabel="Records"
          />

          <section className="card" aria-live="polite">
            <h2 className="section-title">
              Batch Result ({batchResult.total_records} records |{" "}
              {batchResult.inference_latency_ms.toFixed(2)} ms total |{" "}
              {batchResult.latency_ms_per_sample.toFixed(3)} ms/sample)
            </h2>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th scope="col">#</th>
                    <th scope="col">Prediction</th>
                    <th scope="col">Label</th>
                    <th scope="col">Attack Probability</th>
                    <th scope="col">Client Breakdown</th>
                  </tr>
                </thead>
                <tbody>
                  {batchResult.predictions.map((p, idx) => (
                    <tr key={idx}>
                      <td className="mono">{idx}</td>
                      <td>
                        <span
                          className={`badge ${
                            p.predicted_label === 1 ? "badge-attack" : "badge-normal"
                          }`}
                        >
                          {p.prediction}
                        </span>
                      </td>
                      <td className="mono">{p.predicted_label}</td>
                      <td className="mono">{p.attack_probability.toFixed(6)}</td>
                      <td className="mono">
                        {p.client_probabilities
                          ? Object.entries(p.client_probabilities)
                              .map(([k, v]) => `C${k}:${v.toFixed(3)}`)
                              .join(" | ")
                          : "N/A"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </>
  );
}
