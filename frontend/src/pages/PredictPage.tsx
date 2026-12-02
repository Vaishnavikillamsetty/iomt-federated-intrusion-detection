import { useState } from "react";
import { Send } from "lucide-react";
import { apiClient, ApiError, parseFeaturePayload } from "../api/client";
import type {
  BatchPredictionResponse,
  InputMode,
  ModelId,
  SinglePredictionResponse,
} from "../api/types";
import { ErrorBanner } from "../components/ErrorBanner";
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

  return (
    <>
      <ScopeBanner text="Prediction Inspector sends explicit single or batch WUSTL-EHMS-2020 feature payloads (31 features) to the FastAPI backend. Client-side checks are for usability only; backend Pydantic and PreprocessingService validation is authoritative." />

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
        <section className="card" aria-live="polite">
          <h2 className="section-title">Single Prediction Result</h2>
          <div className="grid-kpi">
            <div>
              <p className="kpi-label">Prediction</p>
              <span
                className={`badge ${
                  singleResult.predicted_label === 1 ? "badge-attack" : "badge-normal"
                }`}
              >
                {singleResult.prediction} (label={singleResult.predicted_label})
              </span>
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
              <p className="kpi-label">Client Probabilities</p>
              <p className="mono">
                {singleResult.client_probabilities
                  ? Object.entries(singleResult.client_probabilities)
                      .map(([k, v]) => `C${k}:${v.toFixed(4)}`)
                      .join(" | ")
                  : "N/A (centralized)"}
              </p>
            </div>
          </div>
        </section>
      )}

      {batchResult && (
        <section className="card" aria-live="polite">
          <h2 className="section-title">
            Batch Result ({batchResult.total_records} records |{" "}
            {batchResult.inference_latency_ms.toFixed(2)} ms total)
          </h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">#</th>
                  <th scope="col">Prediction</th>
                  <th scope="col">Label</th>
                  <th scope="col">Attack Probability</th>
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
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}
