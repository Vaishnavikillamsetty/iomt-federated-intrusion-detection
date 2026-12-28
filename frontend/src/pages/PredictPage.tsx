import { useEffect, useState } from "react";
import { CircleCheck, Send, ShieldAlert } from "lucide-react";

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
import { BarList } from "../components/charts/BarList";
import { DatasetTag } from "../components/DatasetTag";
import { ErrorBanner } from "../components/ErrorBanner";
import { PageIntro } from "../components/PageIntro";
import { Panel } from "../components/Panel";
import { Segmented } from "../components/Segmented";
import { attackName, DATASETS, datasetInfo } from "../datasets";
import { count, percent } from "../format";

type FeatureObject = Record<string, string | number>;

// WUSTL sample records. tests/test_review_fixes.py reads them from this file and checks the answers.
// The samples of the other two datasets come from the backend (/metrics/datasets).
// "PRESCALED" records are already scaled. Only the three older WUSTL models accept them.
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

type SampleKind = "normal" | "attack" | "missed";

const SAMPLE_TRUTH: Record<SampleKind, string> = {
  normal: "This sample really is normal traffic.",
  attack: "This sample really is an attack.",
  missed:
    "This sample really is a spoofing attack. The main model misses it because of the privacy noise. " +
    "The model without noise finds it.",
};

const MODELS = {
  fedlgbm_secagg_dp: "Our model, with privacy noise (main)",
  fedlgbm_secagg: "Our model, without privacy noise",
  centralized_baseline: "All data on one computer (comparison)",
  federated_iid: "Older federated version, equal gateways",
  federated_non_iid: "Older federated version, different gateways",
} as const;

type ModelVariant = keyof typeof MODELS;

function modelIdFor(dataset: DatasetId, task: TaskType, variant: ModelVariant): ModelId {
  const isOldModel = !variant.startsWith("fedlgbm");
  if (dataset === "wustl_ehms" && task === "binary" && isOldModel) return variant;
  return task === "binary" ? `${dataset}__${variant}` : `${dataset}__multiclass__${variant}`;
}

function rawInputMode(dataset: DatasetId): InputMode {
  return dataset === "wustl_ehms" ? "raw_wustl" : "raw_dataset";
}

function sampleRecord(
  dataset: DatasetId,
  kind: SampleKind,
  scaled: boolean,
  meta: MultiDatasetMetricsResponse | null
): FeatureObject | undefined {
  if (dataset !== "wustl_ehms") {
    return kind === "missed" ? undefined : meta?.reports[dataset]?.sample_records?.[kind];
  }
  if (kind === "missed") return SAMPLE_RAW_MISSED_ATTACK;
  if (scaled) return kind === "attack" ? SAMPLE_PRESCALED_ATTACK : SAMPLE_PRESCALED_NORMAL;
  return kind === "attack" ? SAMPLE_RAW_ATTACK : SAMPLE_RAW_NORMAL;
}

function errorText(err: unknown): string {
  return err instanceof ApiError ? err.detailText : "The backend did not answer.";
}

export function PredictPage() {
  const [meta, setMeta] = useState<MultiDatasetMetricsResponse | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .getMetricsDatasets(controller.signal)
      .then(setMeta)
      .catch(() => {
        // Only the sample records of two datasets are missing then. The page says so when one is needed.
      });
    return () => controller.abort();
  }, []);

  return (
    <>
      <PageIntro title="Ask the models">
        The three datasets record different features, so each one has its own model. Pick a dataset, give the model a
        record, and it answers Normal or Attack.
      </PageIntro>
      <CheckAllDatasets meta={meta} />
      <CheckOwnRecord meta={meta} />
    </>
  );
}

/** Sends one test record of each dataset to the main model of that dataset. */
function CheckAllDatasets({ meta }: { meta: MultiDatasetMetricsResponse | null }) {
  const [answers, setAnswers] = useState<Partial<Record<DatasetId, SinglePredictionResponse>>>({});
  const [truth, setTruth] = useState<"normal" | "attack" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async (kind: "normal" | "attack") => {
    setBusy(true);
    setError(null);
    try {
      const results = await Promise.all(
        DATASETS.map(({ id }) => {
          const features = sampleRecord(id, kind, false, meta);
          if (!features) throw new ApiError(0, "no_sample", "The sample records are not loaded yet. Try again.");
          return apiClient.predictSingle({
            model_id: modelIdFor(id, "binary", "fedlgbm_secagg_dp"),
            input_mode: rawInputMode(id),
            features,
          });
        })
      );
      setAnswers(Object.fromEntries(DATASETS.map(({ id }, index) => [id, results[index]])));
      setTruth(kind);
    } catch (err: unknown) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Panel
      title="One record from each dataset"
      description="Sends a real test record to all three main models at the same time."
      actions={
        <div className="btn-row">
          <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => void run("normal")}>
            Check normal records
          </button>
          <button type="button" className="btn btn-primary" disabled={busy} onClick={() => void run("attack")}>
            Check attack records
          </button>
        </div>
      }
    >
      {error && <ErrorBanner title="Check failed" message={error} />}
      <div className="three-columns">
        {DATASETS.map(({ id, color }) => {
          const answer = answers[id];
          return (
            <div key={id} className="answer-card" style={{ "--dataset-color": color } as React.CSSProperties}>
              <DatasetTag id={id} />
              {answer ? (
                <div key={answer.attack_probability} className="answer-body">
                  <Verdict isAttack={answer.is_intrusion} text={answer.prediction} />
                  <ProbabilityMeter value={answer.attack_probability} color={color} />
                  <p className="muted-text">
                    The record really is {truth === "attack" ? "an attack" : "normal"}, so the answer is{" "}
                    {answer.is_intrusion === (truth === "attack") ? "correct" : "wrong"}.
                  </p>
                </div>
              ) : (
                <p className="muted-text">No record checked yet.</p>
              )}
            </div>
          );
        })}
      </div>
    </Panel>
  );
}

/** The form for one record, or a list of records, of one dataset. */
function CheckOwnRecord({ meta }: { meta: MultiDatasetMetricsResponse | null }) {
  const [dataset, setDataset] = useState<DatasetId>("wustl_ehms");
  const [task, setTask] = useState<TaskType>("binary");
  const [variant, setVariant] = useState<ModelVariant>("fedlgbm_secagg_dp");
  const [scaled, setScaled] = useState(false);
  const [text, setText] = useState("");
  const [sample, setSample] = useState<SampleKind | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [single, setSingle] = useState<SinglePredictionResponse | null>(null);
  const [batch, setBatch] = useState<BatchPredictionResponse | null>(null);

  const modelId = modelIdFor(dataset, task, variant);
  const acceptsScaled = dataset === "wustl_ehms" && !variant.startsWith("fedlgbm");
  const useScaled = scaled && acceptsScaled;
  const featureCount = datasetInfo(dataset).features;

  const clearAnswer = () => {
    setError(null);
    setSingle(null);
    setBatch(null);
  };

  const changeDataset = (next: DatasetId) => {
    setDataset(next);
    setText("");
    setSample(null);
    clearAnswer();
  };

  const loadSample = (kind: SampleKind) => {
    clearAnswer();
    const record = sampleRecord(dataset, kind, useScaled, meta);
    if (!record) {
      setError("The sample records are not loaded yet. Try again.");
      return;
    }
    setText(JSON.stringify(record, null, 2));
    setSample(kind);
  };

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    clearAnswer();
    const isList = text.trim().startsWith("[");
    const parsed = parseFeaturePayload(text, isList);
    if (parsed.error || !parsed.data) {
      setError(parsed.error ?? "The record could not be read.");
      return;
    }
    const target = {
      model_id: modelId,
      input_mode: useScaled ? ("prescaled_processed" as const) : rawInputMode(dataset),
    };
    setBusy(true);
    try {
      if (isList) {
        const features = parsed.data as Array<Record<string, unknown>>;
        setBatch(await apiClient.predictBatch({ ...target, features }));
      } else {
        setSingle(await apiClient.predictSingle({ ...target, features: parsed.data as Record<string, unknown> }));
      }
    } catch (err: unknown) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Panel title="Your own record" description="Load a sample, change some values, and see how the answer changes.">
      <div className="btn-row">
        <Segmented
          label="Dataset"
          value={dataset}
          onChange={changeDataset}
          options={DATASETS.map(({ id }) => ({ value: id, label: <DatasetTag id={id} /> }))}
        />
      </div>

      <form className="predict-form" onSubmit={handleSubmit}>
        <div className="predict-input">
          <div className="form-grid">
            <div className="field">
              <label htmlFor="predict-task">Question</label>
              <select
                id="predict-task"
                value={task}
                onChange={(e) => {
                  setTask(e.target.value as TaskType);
                  setSample(null);
                  clearAnswer();
                }}
              >
                <option value="binary">Is it an attack?</option>
                <option value="multiclass">Which type of attack is it?</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="predict-model">Model</label>
              <select
                id="predict-model"
                value={variant}
                onChange={(e) => {
                  setVariant(e.target.value as ModelVariant);
                  clearAnswer();
                }}
              >
                {Object.entries(MODELS).map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="btn-row">
            <button type="button" className="btn btn-secondary" onClick={() => loadSample("normal")}>
              Load normal sample
            </button>
            <button type="button" className="btn btn-secondary" onClick={() => loadSample("attack")}>
              Load attack sample
            </button>
            {dataset === "wustl_ehms" && task === "binary" && !useScaled && (
              <button type="button" className="btn btn-secondary" onClick={() => loadSample("missed")}>
                Load hidden attack
              </button>
            )}
          </div>

          <div className="field">
            <label htmlFor="predict-record">Record with {featureCount} features (JSON)</label>
            <textarea
              id="predict-record"
              className="mono"
              rows={14}
              spellCheck={false}
              value={text}
              placeholder={'Load a sample, or paste one record { ... } or a list of records [ ... ]'}
              onChange={(e) => {
                setText(e.target.value);
                setSample(null);
              }}
            />
          </div>

          {acceptsScaled && (
            <label className="check-line">
              <input type="checkbox" checked={scaled} onChange={(e) => setScaled(e.target.checked)} />
              The values are already scaled
            </label>
          )}

          <div className="btn-row">
            <button type="submit" className="btn btn-primary" disabled={busy || !text.trim()}>
              <Send size={14} aria-hidden="true" />
              {busy ? "Checking" : "Check record"}
            </button>
          </div>
        </div>

        <div className="predict-answer" aria-live="polite">
          {error && <ErrorBanner title="The record was not checked" message={error} />}
          {single && <SingleAnswer result={single} dataset={dataset} />}
          {single && sample && <p className="sample-truth">{SAMPLE_TRUTH[sample]}</p>}
          {batch && <BatchAnswer result={batch} />}
          {!error && !single && !batch && <p className="muted-text">The answer of the model appears here.</p>}
        </div>
      </form>
    </Panel>
  );
}

function SingleAnswer({ result, dataset }: { result: SinglePredictionResponse; dataset: DatasetId }) {
  const { color } = datasetInfo(dataset);
  const classes = Object.entries(result.class_probabilities ?? {}).sort((a, b) => b[1] - a[1]);
  const gateways = Object.entries(result.client_probabilities ?? {});

  return (
    <div className="answer-body">
      <Verdict isAttack={result.is_intrusion} text={attackName(result.prediction)} />
      <ProbabilityMeter value={result.attack_probability} color={color} />
      {classes.length > 2 && (
        <div>
          <h4>Probability of each type</h4>
          <BarList
            label="Probability of each type"
            max={1}
            items={classes.map(([name, value]) => ({ label: attackName(name), value, text: percent(value), color }))}
          />
        </div>
      )}
      {gateways.length > 0 && (
        <div>
          <h4>Attack probability from each gateway model</h4>
          <BarList
            label="Attack probability from each gateway model"
            max={1}
            items={gateways.map(([id, value]) => ({
              label: `Gateway ${Number(id) + 1}`,
              value,
              text: percent(value),
              color,
            }))}
          />
        </div>
      )}
      <p className="muted-text">Answered in {result.inference_latency_ms.toFixed(2)} ms.</p>
      <details className="details-box">
        <summary>Full answer of the backend</summary>
        <pre className="json-preview">{JSON.stringify(result, null, 2)}</pre>
      </details>
    </div>
  );
}

function BatchAnswer({ result }: { result: BatchPredictionResponse }) {
  const attacks = result.predictions.filter((item) => item.is_intrusion).length;
  return (
    <div className="answer-body">
      <p className="verdict">
        {count(attacks)} of {count(result.total_records)} records are attacks
      </p>
      <div className="table-wrap feed">
        <table>
          <thead>
            <tr>
              <th scope="col">Record</th>
              <th scope="col">Answer</th>
              <th scope="col">Attack probability</th>
            </tr>
          </thead>
          <tbody>
            {result.predictions.map((item, index) => (
              <tr key={index}>
                <td className="mono">{index + 1}</td>
                <td>
                  <span className={`badge ${item.is_intrusion ? "badge-attack" : "badge-normal"}`}>
                    {attackName(item.prediction)}
                  </span>
                </td>
                <td className="mono">{percent(item.attack_probability)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function Verdict({ isAttack, text }: { isAttack: boolean; text: string }) {
  return (
    <p className={`verdict ${isAttack ? "attack" : "normal"}`}>
      {isAttack ? <ShieldAlert size={22} aria-hidden="true" /> : <CircleCheck size={22} aria-hidden="true" />}
      {text}
    </p>
  );
}

function ProbabilityMeter({ value, color }: { value: number; color: string }) {
  return (
    <BarList
      label="Attack probability"
      max={1}
      items={[{ label: "Attack probability", value, text: percent(value), color }]}
    />
  );
}
