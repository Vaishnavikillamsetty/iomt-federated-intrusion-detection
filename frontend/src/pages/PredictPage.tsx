import { useEffect, useState } from "react";
import { Braces, FileCheck2, Send, ShieldAlert, Terminal } from "lucide-react";
import { apiClient, ApiError, parseFeaturePayload } from "../api/client";
import type {
  BatchPredictionResponse,
  DatasetId,
  InputMode,
  ModelId,
  MultiDatasetMetricsResponse,
  SinglePredictionResponse,
  TaskType,
} from "../api/types";
import { DonutChart } from "../components/charts/DonutChart";
import { ErrorBanner } from "../components/ErrorBanner";
import { MetricComparisonChart } from "../components/MetricComparisonChart";
import { ScopeBanner } from "../components/ScopeBanner";

type FeatureObject = Record<string, string | number>;

// Authentic feature vectors taken verbatim from dataset/processed/test.csv (31 features)
// and dataset/raw WUSTL-EHMS-2020 (excluding Dir/Label/Attack Category metadata columns).
const SAMPLE_PRESCALED_NORMAL: FeatureObject = {
  Flgs: 0.2228296532484159,
  Sport: 1.384543748657444,
  SrcBytes: -0.0204489018844798,
  DstBytes: -0.0563093026259323,
  SrcLoad: -0.6452221797027815,
  DstLoad: -0.3601196656337455,
  SIntPkt: -0.0446952766254291,
  DIntPkt: -0.0548072018047459,
  SIntPktAct: -0.0195747534793249,
  SrcJitter: -0.0205394358234802,
  DstJitter: -0.0594574535357332,
  sMaxPktSz: -0.0195747573227828,
  dMaxPktSz: 0.0087527561846182,
  sMinPktSz: -0.0151613799869202,
  Dur: -0.0822702975728388,
  TotPkts: -0.0518984598366253,
  TotBytes: -0.0404780490201451,
  Load: -0.6112639976585764,
  Loss: -0.026914631268523,
  pLoss: -0.0293690166893478,
  pSrcLoss: -0.0289376054687953,
  pDstLoss: -0.0239567814540818,
  Rate: -0.4637633692930863,
  Temp: -0.2178002054894716,
  SpO2: 0.8901461330512384,
  Pulse_Rate: -0.6436872077948669,
  SYS: -0.1001688069370427,
  DIA: -1.3306831016288372,
  Heart_rate: -0.6811722458131374,
  Resp_Rate: 0.8642388284009546,
  ST: 0.9870175815732662,
};

// The same record as SAMPLE_RAW_ATTACK, already scaled.
const SAMPLE_PRESCALED_ATTACK: FeatureObject = {
  Flgs: -3.992849032990459,
  Sport: 1.4556877496362426,
  SrcBytes: -7.309179601708382,
  DstBytes: -3.4405709807056857,
  SrcLoad: -2.662119382683575,
  DstLoad: -1.438378523468646,
  SIntPkt: 27.931732050054816,
  DIntPkt: 28.45943275504745,
  SIntPktAct: -0.0195747534793249,
  SrcJitter: -0.0242937400562716,
  DstJitter: 16.102664148818775,
  sMaxPktSz: -0.0195747573227828,
  dMaxPktSz: 0.0087527561846182,
  sMinPktSz: 65.95705673643522,
  Dur: 2.7386263080541497,
  TotPkts: -12.715122659973376,
  TotBytes: -6.590896874338053,
  Load: -2.501431916530528,
  Loss: -0.026914631268523,
  pLoss: -0.0293690166893478,
  pSrcLoss: -0.0289376054687953,
  pDstLoss: -0.0239567814540818,
  Rate: -1.8730352439680804,
  Temp: 0.216452936281434,
  SpO2: -0.6020803496572368,
  Pulse_Rate: 3.0087164544654765,
  SYS: 0.1375989184482048,
  DIA: -0.3451279986333663,
  Heart_rate: 4.77628837008991,
  Resp_Rate: -0.0893500392287598,
  ST: -0.1701367271793456,
};

const SAMPLE_RAW_NORMAL: FeatureObject = {
  Flgs: "e",
  Sport: "58059",
  SrcBytes: 496,
  DstBytes: 186,
  SrcLoad: 276914.0,
  DstLoad: 92305.0,
  SIntPkt: 3.582333,
  DIntPkt: 1.9015,
  SIntPktAct: 0.0,
  SrcJitter: 2.946239,
  DstJitter: 1.6235,
  sMaxPktSz: 310,
  dMaxPktSz: 66,
  sMinPktSz: 60,
  Dur: 0.010747,
  TotPkts: 7,
  TotBytes: 682,
  Load: 369219.0,
  Loss: 0,
  pLoss: 0.0,
  pSrcLoss: 0.0,
  pDstLoss: 0.0,
  Rate: 558.295,
  Temp: 28.9,
  SpO2: 0,
  Pulse_Rate: 0,
  SYS: 0,
  DIA: 0,
  Heart_rate: 0,
  Resp_Rate: 0,
  ST: 0.0,
};

// A Data Alteration record from the unseen test rows that every WUSTL model detects.
const SAMPLE_RAW_ATTACK: FeatureObject = {
  Flgs: "M",
  Sport: "64273",
  SrcBytes: 310,
  DstBytes: 126,
  SrcLoad: 0,
  DstLoad: 717.769,
  SIntPkt: 3039.511,
  DIntPkt: 1519.72,
  SIntPktAct: 0,
  SrcJitter: 0,
  DstJitter: 817.544,
  sMaxPktSz: 310,
  dMaxPktSz: 66,
  sMinPktSz: 310,
  Dur: 0.702176,
  TotPkts: 3,
  TotBytes: 436,
  Load: 717.769,
  Loss: 0,
  pLoss: 0,
  pSrcLoss: 0,
  pDstLoss: 0,
  Rate: 2.848,
  Temp: 27.1,
  SpO2: 97,
  Pulse_Rate: 99,
  SYS: 144,
  DIA: 78,
  Heart_rate: 107,
  Resp_Rate: 19,
  ST: 0.24,
};

// A Spoofing record from the unseen test rows. The model without noise detects it, the privacy model
// misses it. It shows the cost of the privacy noise.
const SAMPLE_RAW_MISSED_ATTACK: FeatureObject = {
  Flgs: "eR",
  Sport: "54393",
  SrcBytes: 496,
  DstBytes: 186,
  SrcLoad: 252546,
  DstLoad: 84182,
  SIntPkt: 3.928,
  DIntPkt: 2.4865,
  SIntPktAct: 0,
  SrcJitter: 2.893152,
  DstJitter: 2.4345,
  sMaxPktSz: 310,
  dMaxPktSz: 66,
  sMinPktSz: 60,
  Dur: 0.011784,
  TotPkts: 7,
  TotBytes: 682,
  Load: 336728,
  Loss: 0,
  pLoss: 0,
  pSrcLoss: 0,
  pDstLoss: 0,
  Rate: 509.165,
  Temp: 27.9,
  SpO2: 98,
  Pulse_Rate: 73,
  SYS: 148,
  DIA: 84,
  Heart_rate: 73,
  Resp_Rate: 19,
  ST: 0.3,
};

function getSamplePayload(mode: InputMode, kind: "normal" | "attack"): FeatureObject {
  if (mode === "raw_wustl") {
    return kind === "attack" ? SAMPLE_RAW_ATTACK : SAMPLE_RAW_NORMAL;
  }
  return kind === "attack" ? SAMPLE_PRESCALED_ATTACK : SAMPLE_PRESCALED_NORMAL;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

type ModelVariant =
  | "centralized_baseline"
  | "federated_iid"
  | "federated_non_iid"
  | "fedlgbm_secagg_dp"
  | "fedlgbm_secagg";

// Federated LightGBM (Flower + SecAgg+ / DP) models read raw feature values, not scaled ones.
function isRawFeatureVariant(variant: ModelVariant): boolean {
  return variant === "fedlgbm_secagg_dp" || variant === "fedlgbm_secagg";
}

const DATASET_LABELS: Record<DatasetId, string> = {
  wustl_ehms: "WUSTL-EHMS-2020 (31 features)",
  ecu_ioht: "ECU-IoHT (14 features)",
  ciciomt2024: "CICIoMT2024 WiFi+MQTT (45 features)",
};

const DATASET_FEATURE_COUNTS: Record<DatasetId, number> = {
  wustl_ehms: 31,
  ecu_ioht: 14,
  ciciomt2024: 45,
};

function resolveBackendModelId(dataset: DatasetId, task: TaskType, variant: ModelVariant): ModelId {
  if (dataset === "wustl_ehms" && task === "binary" && !isRawFeatureVariant(variant)) {
    return variant;
  }
  return task === "binary" ? `${dataset}__${variant}` : `${dataset}__multiclass__${variant}`;
}

export function PredictPage() {
  const [datasetId, setDatasetId] = useState<DatasetId>("wustl_ehms");
  const [taskType, setTaskType] = useState<TaskType>("binary");
  const [modelVariant, setModelVariant] = useState<ModelVariant>("fedlgbm_secagg_dp");
  const [inputMode, setInputMode] = useState<InputMode>("raw_wustl");
  const [isBatch, setIsBatch] = useState(false);
  const [rawJson, setRawJson] = useState("");
  const [datasetsMeta, setDatasetsMeta] = useState<MultiDatasetMetricsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [singleResult, setSingleResult] = useState<SinglePredictionResponse | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .getMetricsDatasets(controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) setDatasetsMeta(res);
      })
      .catch(() => {
        // Optional helper metadata for non-WUSTL sample payloads; WUSTL samples still work offline.
      });
    return () => controller.abort();
  }, []);

  const modelId = resolveBackendModelId(datasetId, taskType, modelVariant);
  const activeFeatureCount =
    datasetsMeta?.reports?.[datasetId]?.num_features ?? DATASET_FEATURE_COUNTS[datasetId];

  const loadSample = (kind: "normal" | "attack", targetMode: InputMode = inputMode) => {
    setError(null);
    if (datasetId === "wustl_ehms") {
      const wustlMode: InputMode = targetMode === "raw_dataset" ? "raw_wustl" : targetMode;
      const sample = getSamplePayload(wustlMode, kind);
      setRawJson(JSON.stringify(isBatch ? [sample] : sample, null, 2));
      return;
    }

    const remoteSample = datasetsMeta?.reports?.[datasetId]?.sample_records?.[kind];
    if (remoteSample) {
      setRawJson(JSON.stringify(isBatch ? [remoteSample] : remoteSample, null, 2));
      return;
    }
    setError(`Sample ${kind} record for ${datasetId} is unavailable from /metrics/datasets.`);
  };

  const loadMissedAttack = () => {
    setError(null);
    setRawJson(JSON.stringify(isBatch ? [SAMPLE_RAW_MISSED_ATTACK] : SAMPLE_RAW_MISSED_ATTACK, null, 2));
  };

  const handleDatasetChange = (nextDs: DatasetId) => {
    setDatasetId(nextDs);
    setError(null);
    setSingleResult(null);
    setBatchResult(null);
    if (nextDs === "wustl_ehms") {
      if (inputMode === "raw_dataset") setInputMode("raw_wustl");
    } else {
      setInputMode("raw_dataset");
      const remoteSample = datasetsMeta?.reports?.[nextDs]?.sample_records?.normal;
      if (remoteSample) {
        setRawJson(JSON.stringify(isBatch ? [remoteSample] : remoteSample, null, 2));
      } else {
        setRawJson("");
      }
    }
  };

  const handleInputModeChange = (nextMode: InputMode) => {
    setError(null);
    const trimmed = rawJson.trim();
    if (trimmed) {
      try {
        const current = JSON.parse(trimmed) as unknown;
        const prevNormal = getSamplePayload(inputMode, "normal");
        const prevAttack = getSamplePayload(inputMode, "attack");
        const matchKind = (obj: unknown): "normal" | "attack" | null => {
          const serialized = JSON.stringify(obj);
          if (serialized === JSON.stringify(prevNormal)) return "normal";
          if (serialized === JSON.stringify(prevAttack)) return "attack";
          return null;
        };

        if (isBatch && Array.isArray(current) && current.length > 0) {
          const kinds = current.map(matchKind);
          if (kinds.every((k) => k !== null)) {
            const converted = kinds.map((k) => getSamplePayload(nextMode, k!));
            setRawJson(JSON.stringify(converted, null, 2));
          }
        } else if (!isBatch) {
          const detected = matchKind(current);
          if (detected) {
            setRawJson(JSON.stringify(getSamplePayload(nextMode, detected), null, 2));
          }
        }
      } catch {
        // Preserve custom or incomplete JSON text as-is.
      }
    }
    setInputMode(nextMode);
  };

  const handleRequestModeChange = (nextBatch: boolean) => {
    setError(null);
    setIsBatch(nextBatch);
    const trimmed = rawJson.trim();
    if (!trimmed) return;
    try {
      const current = JSON.parse(trimmed) as unknown;
      if (nextBatch && isPlainObject(current)) {
        setRawJson(JSON.stringify([current], null, 2));
      } else if (!nextBatch && Array.isArray(current) && current.length > 0 && isPlainObject(current[0])) {
        setRawJson(JSON.stringify(current[0], null, 2));
      }
    } catch {
      // Preserve custom or incomplete JSON text as-is.
    }
  };

  const handleFormatJson = () => {
    if (!rawJson.trim()) return;
    try {
      const parsed = JSON.parse(rawJson) as unknown;
      setRawJson(JSON.stringify(parsed, null, 2));
      setError(null);
    } catch (err: unknown) {
      setError(err instanceof Error ? `Invalid JSON syntax: ${err.message}` : "Invalid JSON syntax.");
    }
  };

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
        { label: "Normal", value: normalProb, color: "#22c55e" },
        { label: "Attack", value: singleResult.attack_probability, color: "#ef4444" },
      ]
    : [];

  const singleBarItems = singleResult
    ? [
        {
          label: "Normal (1 - P)",
          value: normalProb,
          displayValue: `${(normalProb * 100).toFixed(2)}%`,
          color: "#22c55e",
        },
        {
          label: "Attack (P)",
          value: singleResult.attack_probability,
          displayValue: `${(singleResult.attack_probability * 100).toFixed(2)}%`,
          color: "#ef4444",
        },
      ]
    : [];

  const batchNormalCount = batchResult
    ? batchResult.predictions.filter((p) => p.predicted_label === 0).length
    : 0;
  const batchAttackCount = batchResult
    ? batchResult.predictions.filter((p) => p.predicted_label > 0).length
    : 0;
  const batchSlices = batchResult
    ? [
        { label: "Predicted Normal", value: batchNormalCount, color: "#22c55e" },
        { label: "Predicted Attack", value: batchAttackCount, color: "#ef4444" },
      ]
    : [];

  return (
    <>
      <ScopeBanner text="Prediction Lab sends explicit single or batch feature payloads to the FastAPI backend with strict per-dataset schema validation (WUSTL-EHMS-2020: 31, ECU-IoHT: 14, CICIoMT2024: 45). Backend Pydantic validation is authoritative." />

      {error && <ErrorBanner title="Prediction Validation / API Error" message={error} />}

      <div className="split-ide">
        {/* Left Pane: IDE Request Editor */}
        <section className="card" aria-label="Prediction request editor">
          <div className="card-header-row">
            <h2 className="section-title" style={{ margin: 0 }}>
              <Terminal size={16} aria-hidden="true" />
              Run Inference (POST /predict or POST /predict/batch)
            </h2>
            <span className="muted-text mono">
              {activeFeatureCount} {datasetId} features ({modelId})
            </span>
          </div>

          <div className="btn-row" aria-label="Authentic sample records">
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => loadSample("normal")}
              disabled={loading}
            >
              <FileCheck2 size={14} aria-hidden="true" />
              Load Sample Normal Record
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => loadSample("attack")}
              disabled={loading}
            >
              <ShieldAlert size={14} aria-hidden="true" />
              Load Sample Attack Record
            </button>
            {datasetId === "wustl_ehms" && inputMode === "raw_wustl" ? (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={loadMissedAttack}
                disabled={loading}
                title="A real Spoofing record that the privacy model misses and the model without noise detects"
              >
                <ShieldAlert size={14} aria-hidden="true" />
                Load Missed Attack Example
              </button>
            ) : null}
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleFormatJson}
              disabled={loading || !rawJson.trim()}
            >
              <Braces size={14} aria-hidden="true" />
              Format JSON
            </button>
          </div>

          <form onSubmit={handleSubmit} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="pred-dataset">Target Dataset</label>
                <select
                  id="pred-dataset"
                  value={datasetId}
                  onChange={(e) => handleDatasetChange(e.target.value as DatasetId)}
                >
                  {(Object.keys(DATASET_LABELS) as DatasetId[]).map((did) => (
                    <option key={did} value={did}>
                      {DATASET_LABELS[did]}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label htmlFor="pred-task">Classification Task</label>
                <select
                  id="pred-task"
                  value={taskType}
                  onChange={(e) => setTaskType(e.target.value as TaskType)}
                >
                  <option value="binary">Binary (Normal vs Attack)</option>
                  <option value="multiclass">Multi-Class Attack Families</option>
                </select>
              </div>

              <div className="field">
                <label htmlFor="pred-model">Authoritative Model</label>
                <select
                  id="pred-model"
                  value={modelVariant}
                  onChange={(e) => {
                    const next = e.target.value as ModelVariant;
                    setModelVariant(next);
                    if (isRawFeatureVariant(next) && inputMode === "prescaled_processed") {
                      handleInputModeChange(datasetId === "wustl_ehms" ? "raw_wustl" : "raw_dataset");
                    }
                  }}
                >
                  <option value="fedlgbm_secagg_dp">fedlgbm_secagg_dp (Flower + SecAgg+ + DP)</option>
                  <option value="fedlgbm_secagg">fedlgbm_secagg (Flower + SecAgg+, no DP)</option>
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
                  onChange={(e) => handleInputModeChange(e.target.value as InputMode)}
                >
                  {!isRawFeatureVariant(modelVariant) ? (
                    <option value="prescaled_processed">prescaled_processed</option>
                  ) : null}
                  {datasetId === "wustl_ehms" ? (
                    <option value="raw_wustl">raw_wustl</option>
                  ) : (
                    <option value="raw_dataset">raw_dataset</option>
                  )}
                </select>
              </div>

              <div className="field">
                <label htmlFor="pred-type">Request Mode</label>
                <select
                  id="pred-type"
                  value={isBatch ? "batch" : "single"}
                  onChange={(e) => handleRequestModeChange(e.target.value === "batch")}
                >
                  <option value="single">Single Record (POST /predict)</option>
                  <option value="batch">Batch (POST /predict/batch, max 500)</option>
                </select>
              </div>
            </div>

            <div className="field">
              <label htmlFor="pred-json">
                {isBatch
                  ? "JSON Array of Feature Objects (1–500 records)"
                  : datasetId === "wustl_ehms"
                    ? "JSON Object of 31 WUSTL Features"
                    : `JSON Object of ${activeFeatureCount} ${datasetId} Features`}
              </label>
              <textarea
                id="pred-json"
                spellCheck={false}
                placeholder={
                  isBatch
                    ? '[{"Flgs": 0.0, "Sport": 0.1, ...}]'
                    : '{"Flgs": 0.0, "Sport": 0.1, ...}'
                }
                value={rawJson}
                onChange={(e) => setRawJson(e.target.value)}
              />
            </div>

            <div className="btn-row">
              <button type="submit" className="btn btn-primary" disabled={loading}>
                <Send size={15} aria-hidden="true" />
                {loading ? "Scoring..." : "Submit Prediction"}
              </button>
            </div>
          </form>
        </section>

        {/* Right Pane: Response & Diagnostic Inspector */}
        <section className="card" aria-label="Prediction output inspector" aria-live="polite">
          <div className="card-header-row">
            <h2 className="section-title" style={{ margin: 0 }}>
              {singleResult
                ? "Single Prediction Result"
                : batchResult
                ? "Batch Inference Inspector"
                : "Response Inspector"}
            </h2>
            {singleResult && (
              <span
                className={`badge ${
                  singleResult.predicted_label > 0 ? "badge-attack" : "badge-normal"
                }`}
              >
                {singleResult.prediction} (label={singleResult.predicted_label})
              </span>
            )}
            {batchResult && (
              <span className="badge badge-info mono">
                {batchResult.total_records} records | {batchAttackCount} attack
              </span>
            )}
          </div>

          {!singleResult && !batchResult && (
            <div className="banner banner-info" role="status">
              <span>
                Load a sample telemetry vector or paste a 31-feature JSON payload and submit to inspect
                detector probabilities, federated client soft-votes, and raw response JSON.
              </span>
            </div>
          )}

          {singleResult && (
            <>
              <div className="grid-2">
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
                  <p className="kpi-value mono">
                    {singleResult.inference_latency_ms.toFixed(3)} ms
                  </p>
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

              {singleResult.class_probabilities && (
                <MetricComparisonChart
                  title="Multi-Class Posterior Distribution"
                  subtitle={`Predicted class probabilities from ${singleResult.model_id}`}
                  items={Object.entries(singleResult.class_probabilities).map(([cname, prob]) => ({
                    label: cname,
                    value: prob,
                    displayValue: `${(prob * 100).toFixed(2)}%`,
                    color: cname.toLowerCase().includes("normal") || cname === "Benign" || cname === "No Attack"
                      ? "#22c55e"
                      : "#ef4444",
                  }))}
                  maxValue={1}
                />
              )}

              <div>
                <p className="kpi-label" style={{ marginBottom: 6 }}>
                  Raw Response JSON
                </p>
                <pre className="json-preview mono" aria-label="Raw JSON response">
                  {JSON.stringify(singleResult, null, 2)}
                </pre>
              </div>
            </>
          )}

          {batchResult && (
            <>
              <div className="grid-2">
                <div>
                  <p className="kpi-label">Model Used</p>
                  <p className="mono" style={{ margin: "4px 0 0", fontWeight: 600 }}>
                    {batchResult.model_id}
                  </p>
                </div>
                <div>
                  <p className="kpi-label">Scored Records</p>
                  <p className="kpi-value mono">{batchResult.total_records}</p>
                </div>
                <div>
                  <p className="kpi-label">Total Batch Latency</p>
                  <p className="kpi-value mono">
                    {batchResult.inference_latency_ms.toFixed(2)} ms
                  </p>
                </div>
                <div>
                  <p className="kpi-label">Per-Sample Latency</p>
                  <p className="kpi-value mono">
                    {batchResult.latency_ms_per_sample.toFixed(3)} ms
                  </p>
                </div>
              </div>

              <div>
                <p className="kpi-label" style={{ marginBottom: 6 }}>
                  Raw Response JSON
                </p>
                <pre className="json-preview mono" aria-label="Raw JSON response">
                  {JSON.stringify(batchResult, null, 2)}
                </pre>
              </div>
            </>
          )}
        </section>
      </div>

      {singleResult && (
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
            {!singleResult.class_probabilities && (
              <div className="banner banner-info" role="note">
                <span>
                  Per-category probabilities are unavailable in binary mode; switch Classification
                  Task to Multi-Class Attack Families to inspect full per-class probabilities.
                </span>
              </div>
            )}
          </div>
        </div>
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
