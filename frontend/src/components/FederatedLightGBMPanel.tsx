import { useEffect, useMemo, useState } from "react";
import { ShieldCheck } from "lucide-react";
import { apiClient } from "../api/client";
import type { FederatedLightGBMResponse, FederatedRunSummary } from "../api/types";
import { LineChart } from "./charts/LineChart";

const DATASET_NAMES: Record<string, string> = {
  wustl_ehms: "WUSTL-EHMS-2020",
  ecu_ioht: "ECU-IoHT",
  ciciomt2024: "CICIoMT2024",
};
const DATASET_ORDER = ["wustl_ehms", "ecu_ioht", "ciciomt2024"];
const EPS_ORDER = ["1", "5", "10", "inf"];

function pct(v: number | null | undefined): string {
  return typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(2)}%` : "N/A";
}

function epsLabel(e: string): string {
  return e === "inf" ? "No DP (∞)" : `ε = ${e}`;
}

function score(r: FederatedRunSummary): number | null {
  return r.task === "binary" ? r.f1 : r.macro_f1;
}

function meanStd(values: number[]): string {
  if (values.length === 0) return "N/A";
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const sd = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, values.length - 1));
  return `${(mean * 100).toFixed(2)}% ± ${(sd * 100).toFixed(2)}`;
}

/**
 * Results of the federated LightGBM trained with Flower + SecAgg+ + Differential Privacy
 * (GET /metrics/federated): accuracy at every privacy level, repeated runs, and the cost of SecAgg+.
 */
export function FederatedLightGBMPanel() {
  const [data, setData] = useState<FederatedLightGBMResponse | null>(null);
  const [failed, setFailed] = useState(false);
  const [dataset, setDataset] = useState("wustl_ehms");
  const [task, setTask] = useState<"binary" | "multiclass">("binary");
  const [partition, setPartition] = useState<"iid" | "non_iid">("iid");

  useEffect(() => {
    const ctrl = new AbortController();
    apiClient
      .getMetricsFederated(ctrl.signal)
      .then((res) => {
        if (!ctrl.signal.aborted) setData(res);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setFailed(true);
      });
    return () => ctrl.abort();
  }, []);

  const runs = useMemo(() => data?.experiments?.runs ?? [], [data]);
  const selected = useMemo(
    () => runs.filter((r) => r.dataset === dataset && r.task === task && r.partition === partition),
    [runs, dataset, task, partition]
  );
  const mainSeed = selected.filter((r) => !r.key.endsWith("nosecagg") && (r.seed === undefined || r.seed === 42));
  const bySweep = EPS_ORDER.map((e) => mainSeed.find((r) => r.epsilon === e)).filter(
    (r): r is FederatedRunSummary => Boolean(r)
  );
  const repeated = selected
    .filter((r) => r.epsilon === "10" && !r.key.endsWith("nosecagg"))
    .map((r) => score(r))
    .filter((v): v is number => typeof v === "number");
  const noSecAgg = selected.filter((r) => r.key.endsWith("nosecagg"));

  if (failed) {
    return (
      <section className="card">
        <p className="muted-text">Could not load the federated LightGBM results from the backend.</p>
      </section>
    );
  }
  if (!data?.experiments) return null;

  const scoreName = task === "binary" ? "Attack F1" : "Macro F1";

  return (
    <section className="card" style={{ marginBottom: 16, display: "grid", gap: 12 }} aria-label="Federated LightGBM results">
      <div className="card-header-row">
        <h2 className="section-title" style={{ margin: 0 }}>
          <ShieldCheck size={16} aria-hidden="true" />
          Federated LightGBM with Flower, SecAgg+ and Differential Privacy
        </h2>
        <div className="btn-row">
          <label htmlFor="fed-dataset" className="muted-text">
            Dataset
          </label>
          <select id="fed-dataset" value={dataset} onChange={(e) => setDataset(e.target.value)}>
            {DATASET_ORDER.map((id) => (
              <option key={id} value={id}>
                {DATASET_NAMES[id]}
              </option>
            ))}
          </select>
          <label htmlFor="fed-task" className="muted-text">
            Task
          </label>
          <select id="fed-task" value={task} onChange={(e) => setTask(e.target.value as "binary" | "multiclass")}>
            <option value="binary">Binary (attack or normal)</option>
            <option value="multiclass">Multiclass (attack type)</option>
          </select>
          <label htmlFor="fed-partition" className="muted-text">
            Data split
          </label>
          <select
            id="fed-partition"
            value={partition}
            onChange={(e) => setPartition(e.target.value as "iid" | "non_iid")}
          >
            <option value="iid">IID (similar data at each gateway)</option>
            <option value="non_iid">Non-IID (uneven data, harder)</option>
          </select>
        </div>
      </div>

      <p className="muted-text">
        Every run uses 3 gateways and Flower SecAgg+. ε (epsilon) is the privacy budget: smaller ε means more noise and
        stronger privacy, “No DP” means SecAgg+ only. δ = 0.00001 in every DP run. The main setting in this project is
        ε = {data.experiments.headline_epsilon}.
      </p>

      <div className="grid-2">
        <LineChart
          title={`${scoreName} at each privacy level`}
          subtitle={`${DATASET_NAMES[dataset]}, ${task}. Left = most private, right = no DP.`}
          points={bySweep.map((r) => ({ xLabel: epsLabel(r.epsilon), yValue: (score(r) ?? 0) * 100 }))}
          color="#22c55e"
          unit="%"
          minY={0}
          maxY={100}
        />
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Privacy</th>
                <th scope="col">Accuracy</th>
                <th scope="col">{scoreName}</th>
                <th scope="col">ROC-AUC</th>
                <th scope="col">Model size</th>
              </tr>
            </thead>
            <tbody>
              {bySweep.map((r) => (
                <tr key={r.key} style={r.epsilon === "10" ? { background: "var(--color-info-bg)" } : undefined}>
                  <td>{epsLabel(r.epsilon)}</td>
                  <td className="mono">{pct(r.accuracy)}</td>
                  <td className="mono">{pct(score(r))}</td>
                  <td className="mono">{typeof r.roc_auc === "number" ? r.roc_auc.toFixed(4) : "N/A"}</td>
                  <td className="mono">{r.model_file_kb.toFixed(1)} KB</td>
                </tr>
              ))}
            </tbody>
          </table>
          {repeated.length > 1 && (
            <p className="muted-text" style={{ marginTop: 8 }}>
              ε = 10 was run {repeated.length} times with different random seeds (different noise and data split):{" "}
              {scoreName} = <span className="mono">{meanStd(repeated)}</span> (mean ± standard deviation).
            </p>
          )}
        </div>
      </div>

      {noSecAgg.length > 0 && (
        <div>
          <h3 className="section-title" style={{ fontSize: 14 }}>
            What does Secure Aggregation cost?
          </h3>
          <p className="muted-text" style={{ marginBottom: 6 }}>
            Same training with SecAgg+ switched on and off. SecAgg+ does not change the model, it only hides each
            gateway’s update from the server. The score stays about the same (small differences come from a different
            random DP noise draw), and the training takes longer because of the extra masking messages.
          </p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Privacy</th>
                  <th scope="col">SecAgg+</th>
                  <th scope="col">{scoreName}</th>
                  <th scope="col">Training time</th>
                </tr>
              </thead>
              <tbody>
                {noSecAgg.flatMap((off) => {
                  const on = mainSeed.find((r) => r.epsilon === off.epsilon);
                  return [on, off]
                    .filter((r): r is FederatedRunSummary => Boolean(r))
                    .map((r) => (
                      <tr key={r.key}>
                        <td>{epsLabel(r.epsilon)}</td>
                        <td>{r.key.endsWith("nosecagg") ? "Off" : "On"}</td>
                        <td className="mono">{pct(score(r))}</td>
                        <td className="mono">{r.wall_time_sec.toFixed(1)} s</td>
                      </tr>
                    ));
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
