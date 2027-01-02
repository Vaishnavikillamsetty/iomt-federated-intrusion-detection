/**
 * PURPOSE: Sends records to the models and shows the answer.
 * HOW:     1. CheckAllDatasets sends one real test record of each dataset to its main model.
 *          2. CheckOwnRecord lets you change the six most important values, or all of them as JSON.
 * VIVA:    The website does not calculate anything. The backend cleans the record and runs the model.
 */
import { useEffect, useState } from "react";
import { CircleCheck, Send, ShieldAlert } from "lucide-react";

import { apiClient, ApiError, parseFeaturePayload } from "../api/client";
import type {
  BatchPredictionResponse,
  DatasetId,
  FeatureObject,
  InputMode,
  SamplesResponse,
  SinglePredictionResponse,
  TaskType,
} from "../api/types";
import { BarList } from "../components/charts/BarList";
import { Gauge } from "../components/charts/Gauge";
import { DatasetTag } from "../components/DatasetTag";
import { ErrorBanner } from "../components/ErrorBanner";
import { PageIntro } from "../components/PageIntro";
import { Panel } from "../components/Panel";
import { Segmented } from "../components/Segmented";
import { attackName, DATASETS, datasetInfo } from "../datasets";
import { count, percent } from "../format";
import { MODEL_KINDS, modelIdFor, type ModelKind } from "../models";

type Samples = SamplesResponse["samples"];
type SampleKind = "normal" | "attack" | "missed";

const SAMPLE_TRUTH: Record<SampleKind, string> = {
  normal: "This sample really is normal traffic.",
  attack: "This sample really is an attack.",
  missed:
    "This sample really is a spoofing attack. The main model misses it because of the privacy noise. " +
    "The model without noise finds it.",
};

function rawInputMode(dataset: DatasetId): InputMode {
  return dataset === "wustl_ehms" ? "raw_wustl" : "raw_dataset";
}

/** Reads the text of the form as one record. Gives null for a list or for text that is not valid JSON. */
function parseRecord(text: string): FeatureObject | null {
  try {
    const value: unknown = JSON.parse(text);
    return value && typeof value === "object" && !Array.isArray(value) ? (value as FeatureObject) : null;
  } catch {
    return null;
  }
}

function errorText(err: unknown): string {
  return err instanceof ApiError ? err.detailText : "The backend did not answer.";
}

export function PredictPage() {
  const [samples, setSamples] = useState<Samples | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .getSamples(controller.signal)
      .then((response) => setSamples(response.samples))
      .catch(() => {
        // Own records can still be checked. The page says so when a sample is needed.
      });
    return () => controller.abort();
  }, []);

  return (
    <>
      <PageIntro title="Ask the models">
        The three datasets record different features, so each one has its own model. Pick a dataset, give the model a
        record, and it answers Normal or Attack.
      </PageIntro>
      <CheckAllDatasets samples={samples} />
      <CheckOwnRecord samples={samples} />
    </>
  );
}

/** Sends one test record of each dataset to the main model of that dataset. */
function CheckAllDatasets({ samples }: { samples: Samples | null }) {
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
          const features = samples?.[id][kind];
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
                  <Gauge value={answer.attack_probability} color={color} limit />
                  <p className="muted-text">
                    The record really is {truth === "attack" ? "an attack" : "normal"}, so the answer is{" "}
                    {answer.is_intrusion === (truth === "attack") ? "correct" : "wrong"}.
                  </p>
                </div>
              ) : (
                <div className="answer-body">
                  <Gauge value={null} color={color} busy={busy} limit />
                  <p className="muted-text">{busy ? "The model is checking." : "No record checked yet."}</p>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </Panel>
  );
}

/** The form for one record, or a list of records, of one dataset. */
function CheckOwnRecord({ samples }: { samples: Samples | null }) {
  const [dataset, setDataset] = useState<DatasetId>("wustl_ehms");
  const [task, setTask] = useState<TaskType>("binary");
  const [variant, setVariant] = useState<ModelKind>("fedlgbm_secagg_dp");
  const [text, setText] = useState("");
  const [sample, setSample] = useState<SampleKind | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [single, setSingle] = useState<SinglePredictionResponse | null>(null);
  const [batch, setBatch] = useState<BatchPredictionResponse | null>(null);

  const featureCount = datasetInfo(dataset).features;

  const clearAnswer = () => {
    setError(null);
    setSingle(null);
    setBatch(null);
  };

  // The form starts with an attack record, so the first check needs only one click.
  useEffect(() => {
    if (!samples || text) return; // never replace a record that somebody already typed
    setText(JSON.stringify(samples[dataset].attack, null, 2));
    setSample("attack");
  }, [samples, dataset]);

  // The text is the only copy of the record. The six fields read from it and write to it.
  const record = parseRecord(text);
  const changeValue = (name: string, value: string) => {
    // A number must stay a number. The sample shows which features are numbers.
    const isNumber = typeof samples?.[dataset].attack[name] === "number";
    setText(JSON.stringify({ ...record, [name]: isNumber && value !== "" ? Number(value) : value }, null, 2));
    setSample(null);
  };

  const changeDataset = (next: DatasetId) => {
    setDataset(next);
    setText("");
    setSample(null);
    clearAnswer();
  };

  const loadSample = (kind: SampleKind) => {
    clearAnswer();
    const sampleRecord = samples?.[dataset][kind];
    if (!sampleRecord) {
      setError("The sample records are not loaded yet. Try again.");
      return;
    }
    setText(JSON.stringify(sampleRecord, null, 2));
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
    const target = { model_id: modelIdFor(dataset, task, variant), input_mode: rawInputMode(dataset) };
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
    <Panel title="Your own record" description="Change some values of a real test record, and see how the answer changes.">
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
                  setVariant(e.target.value as ModelKind);
                  clearAnswer();
                }}
              >
                {Object.entries(MODEL_KINDS).map(([value, { name }]) => (
                  <option key={value} value={value}>
                    {name}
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
            {dataset === "wustl_ehms" && task === "binary" && (
              <button type="button" className="btn btn-secondary" onClick={() => loadSample("missed")}>
                Load hidden attack
              </button>
            )}
          </div>

          {record && (
            <div>
              <h4>The six values that the main model uses most</h4>
              <div className="key-values">
                {datasetInfo(dataset).keyFeatures.map(({ name, label }) => (
                  <div key={name} className="field">
                    <label htmlFor={`value-${name}`}>{label}</label>
                    <input
                      id={`value-${name}`}
                      type={typeof samples?.[dataset].attack[name] === "number" ? "number" : "text"}
                      step="any"
                      value={record[name] ?? ""}
                      onChange={(e) => changeValue(name, e.target.value)}
                    />
                  </div>
                ))}
              </div>
            </div>
          )}

          <details className="details-box">
            <summary>All {featureCount} values, or a list of records</summary>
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
          </details>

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
      {/* Only the Normal or Attack models decide at 50%. The others choose the most likely type. */}
      <Gauge value={result.attack_probability} color={color} limit={classes.length <= 2} />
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
