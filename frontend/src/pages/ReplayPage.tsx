/**
 * PURPOSE: Plays recorded test records like live traffic and shows every answer of the models.
 * HOW:     The backend plays the records. hooks/useReplay.ts asks it for the newest answers.
 * VIVA:    This is recorded data, not a live hospital network. Only an admin can start or stop it.
 */
import { useState } from "react";
import { Play, Square } from "lucide-react";

import { SOURCE_INPUT_MODE_MAP } from "../api/client";
import type { DatasetId, DatasetReplayCounts, PredictionEventItem, ReplayState, SourceDataset } from "../api/types";
import { Legend } from "../components/charts/ColumnChart";
import { ProbabilityTimeline } from "../components/charts/ProbabilityTimeline";
import { DatasetTag } from "../components/DatasetTag";
import { ErrorBanner } from "../components/ErrorBanner";
import { TrafficFlow } from "../components/graphics/TrafficFlow";
import { PageIntro } from "../components/PageIntro";
import { Panel } from "../components/Panel";
import { Segmented } from "../components/Segmented";
import { useAuth } from "../context/AuthContext";
import { DATASETS, type DatasetInfo } from "../datasets";
import { count, percent } from "../format";
import { useReplay } from "../hooks/useReplay";

type Choice = "all_datasets" | DatasetId;

const SOURCES: Record<Choice, SourceDataset> = {
  all_datasets: "all_datasets_test",
  wustl_ehms: "wustl_raw_test",
  ecu_ioht: "ecu_ioht_raw_test",
  ciciomt2024: "ciciomt2024_raw_test",
};

const SPEEDS = {
  slow: { label: "Slow", batch_size: 5, interval_ms: 600 },
  normal: { label: "Normal", batch_size: 20, interval_ms: 300 },
  fast: { label: "Fast", batch_size: 40, interval_ms: 50 },
} as const;

const STATUS_TEXT: Record<ReplayState, string> = {
  stopped: "Stopped",
  running: "Running",
  stopping: "Stopping",
  completed: "Finished",
  error: "Stopped by an error",
};

export function ReplayPage() {
  const { role } = useAuth();
  const { status, events, error, busy, active, start, stop } = useReplay();
  const [choice, setChoice] = useState<Choice>("all_datasets");
  const [model, setModel] = useState("fedlgbm_secagg_dp");
  const [speed, setSpeed] = useState<keyof typeof SPEEDS>("normal");
  const [limit, setLimit] = useState("600");

  const isAdmin = role === "admin";
  const locked = !isAdmin || active || busy;
  const played = Object.keys(status?.per_dataset ?? {});
  const shownDatasets = DATASETS.filter((dataset) => played.length === 0 || played.includes(dataset.id));
  const progress = status?.max_records ? Math.min(1, status.processed_count / status.max_records) : null;

  const handleStart = (event: React.FormEvent) => {
    event.preventDefault();
    const source = SOURCES[choice];
    void start({
      model_id: `${choice}__${model}`,
      source_dataset: source,
      input_mode: SOURCE_INPUT_MODE_MAP[source],
      batch_size: SPEEDS[speed].batch_size,
      interval_ms: SPEEDS[speed].interval_ms,
      max_records: limit === "all" ? null : Number(limit),
    });
  };

  return (
    <>
      <PageIntro title="Recorded traffic, checked as it arrives">
        The page plays test records that the models never saw. The three datasets take turns, and each one is checked
        by its own model. This is recorded traffic, not a live hospital network.
      </PageIntro>

      {error && <ErrorBanner title="Replay" message={error} />}
      {status?.last_error && <ErrorBanner title="Some records could not be checked" message={status.last_error} />}

      <section className="panel" aria-label="Replay controls">
        <form className="replay-controls" onSubmit={handleStart}>
          <div>
            <span className="control-label">Traffic</span>
            <Segmented
              label="Traffic"
              value={choice}
              onChange={setChoice}
              disabled={locked}
              options={[
                { value: "all_datasets", label: "All three datasets" },
                ...DATASETS.map(({ id }) => ({ value: id as Choice, label: <DatasetTag id={id} /> })),
              ]}
            />
          </div>
          <div className="field">
            <label htmlFor="replay-model">Model</label>
            <select id="replay-model" value={model} disabled={locked} onChange={(e) => setModel(e.target.value)}>
              <option value="fedlgbm_secagg_dp">With privacy noise (main)</option>
              <option value="fedlgbm_secagg">Without privacy noise</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="replay-limit">Records</label>
            <select id="replay-limit" value={limit} disabled={locked} onChange={(e) => setLimit(e.target.value)}>
              <option value="300">300</option>
              <option value="600">600</option>
              <option value="3000">3,000</option>
              <option value="all">All test records</option>
            </select>
          </div>
          <div>
            <span className="control-label">Speed</span>
            <Segmented
              label="Speed"
              value={speed}
              onChange={setSpeed}
              disabled={locked}
              options={Object.entries(SPEEDS).map(([value, item]) => ({
                value: value as keyof typeof SPEEDS,
                label: item.label,
              }))}
            />
          </div>
          <div className="btn-row">
            <button type="submit" className="btn btn-primary" disabled={locked}>
              <Play size={14} aria-hidden="true" />
              Start replay
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={!isAdmin || !active || busy}
              onClick={() => void stop()}
            >
              <Square size={14} aria-hidden="true" />
              Stop
            </button>
          </div>
        </form>
        <p className="muted-text">CICIoMT2024 plays a mix of 5,000 test records, because its full test set has 1.6 million.</p>
        {!isAdmin && <p className="muted-text">Only an admin can start or stop the replay. You can watch it here.</p>}

        <div>
          <div className="card-header-row" style={{ marginBottom: 8 }}>
            <span className="btn-row" aria-live="polite">
              {active && <span className="live-dot" aria-hidden="true" />}
              <strong>{status ? STATUS_TEXT[status.status] : "Loading"}</strong>
            </span>
            <span className="muted-text">
              {count(status?.processed_count ?? 0)}
              {status?.max_records ? ` of ${count(status.max_records)}` : ""} records checked,{" "}
              {count(status?.attack_alert_count ?? 0)} alerts
            </span>
          </div>
          {progress !== null && (
            <div className="progress-line" role="progressbar" aria-valuenow={Math.round(progress * 100)} aria-label="Replay progress">
              <span style={{ transform: `scaleX(${progress})` }} />
            </div>
          )}
        </div>
      </section>

      <Panel
        title="From the dataset to the answer"
        description="Each moving dot is a real record of this replay. It goes to the side that its model answered. Not every record gets a dot."
      >
        <TrafficFlow
          datasets={shownDatasets}
          events={events}
          active={active}
          normal={status?.normal_count ?? 0}
          attacks={status?.attack_alert_count ?? 0}
        />
      </Panel>

      <div className="three-columns">
        {shownDatasets.map((dataset) => (
          <StreamCard key={dataset.id} dataset={dataset} counts={status?.per_dataset?.[dataset.id]} />
        ))}
      </div>

      <Panel
        title="How sure the model is"
        description="Each dot is one record. Above the dashed line the answer is Attack."
      >
        {events.length === 0 ? (
          <p className="muted-text">Start a replay to see the records here.</p>
        ) : (
          <div>
            <Legend series={shownDatasets} />
            <ProbabilityTimeline events={[...events].reverse()} />
          </div>
        )}
      </Panel>

      <LiveFeed events={events} />
    </>
  );
}

function StreamCard({ dataset, counts }: { dataset: DatasetInfo; counts?: DatasetReplayCounts }) {
  const checked = counts?.evaluated_records ?? 0;
  const attacks = counts ? counts.true_positive + counts.false_negative : 0;
  const correct = counts && checked > 0 ? (counts.true_positive + counts.true_negative) / checked : null;

  return (
    <article
      className="panel dataset-card stream-card"
      style={{ "--dataset-color": dataset.color } as React.CSSProperties}
    >
      <h3>{dataset.name}</h3>
      <div>
        <div className="big-number">{count(counts?.processed_count ?? 0)}</div>
        <p className="muted-text">records checked</p>
      </div>
      <div className="split-bar" aria-hidden="true">
        <span style={{ flex: counts?.attack_alert_count ?? 0, background: dataset.color }} />
        <span style={{ flex: counts?.normal_count ?? 0, background: "var(--data-neutral)" }} />
      </div>
      <p className="muted-text split-text">
        <span>{count(counts?.attack_alert_count ?? 0)} answered Attack</span>
        <span>{count(counts?.normal_count ?? 0)} answered Normal</span>
      </p>
      <dl className="facts">
        <div>
          <dt>Real attacks found</dt>
          <dd>{checked > 0 ? `${count(counts?.true_positive)} of ${count(attacks)}` : "None yet"}</dd>
        </div>
        <div>
          <dt>Correct answers</dt>
          <dd>{correct === null ? "None yet" : percent(correct)}</dd>
        </div>
      </dl>
    </article>
  );
}

function LiveFeed({ events }: { events: PredictionEventItem[] }) {
  const [filter, setFilter] = useState<"all" | "Attack" | "Normal">("all");
  const shown = events.filter((event) => filter === "all" || event.prediction === filter).slice(0, 60);

  return (
    <Panel
      title="Newest answers"
      description="An alert is high when the attack probability is 85% or more."
      actions={
        <Segmented
          label="Answers to show"
          value={filter}
          onChange={setFilter}
          options={[
            { value: "all", label: "All" },
            { value: "Attack", label: "Attacks" },
            { value: "Normal", label: "Normal" },
          ]}
        />
      }
    >
      {shown.length === 0 ? (
        <p className="muted-text">No records to show yet.</p>
      ) : (
        <div className="table-wrap feed">
          <table>
            <thead>
              <tr>
                <th scope="col">Time</th>
                <th scope="col">Dataset</th>
                <th scope="col">Record</th>
                <th scope="col">Answer</th>
                <th scope="col">Attack probability</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((event) => (
                <tr key={event.event_id}>
                  <td className="mono">{new Date(event.timestamp).toLocaleTimeString([], { hour12: false })}</td>
                  <td>
                    <DatasetTag id={event.dataset_id} />
                  </td>
                  <td className="mono">{count(event.record_index + 1)}</td>
                  <td>
                    <AnswerBadge event={event} />
                  </td>
                  <td>
                    <span className="probability-cell">
                      <span className="meter-track">
                        <span
                          className="meter-fill"
                          style={{
                            display: "block",
                            transform: `scaleX(${event.attack_probability})`,
                            background: "var(--color-text-secondary)",
                          }}
                        />
                      </span>
                      {percent(event.attack_probability)}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

function AnswerBadge({ event }: { event: PredictionEventItem }) {
  if (event.prediction === "Normal") return <span className="badge badge-normal">Normal</span>;
  return event.attack_probability >= 0.85 ? (
    <span className="badge badge-attack">Attack, high alert</span>
  ) : (
    <span className="badge badge-warn">Attack, medium alert</span>
  );
}
