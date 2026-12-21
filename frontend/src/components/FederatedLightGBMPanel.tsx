import { useEffect, useState } from "react";
import { ShieldCheck } from "lucide-react";
import { apiClient } from "../api/client";
import type { FederatedLightGBMResponse, FederatedRunSummary } from "../api/types";

const DATASET_NAMES: Record<string, string> = {
  wustl_ehms: "WUSTL-EHMS-2020",
  ecu_ioht: "ECU-IoHT",
  ciciomt2024: "CICIoMT2024",
};

function pct(v: number | null | undefined): string {
  return typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(2)}%` : "N/A";
}

function epsLabel(e: string): string {
  return e === "inf" ? "∞ (SecAgg+ only)" : e;
}

/**
 * Results of the federated LightGBM trained with Flower + SecAgg+ + Differential Privacy
 * (GET /metrics/federated). Shows the IID runs; non-IID runs are in the JSON artifact.
 */
export function FederatedLightGBMPanel() {
  const [data, setData] = useState<FederatedLightGBMResponse | null>(null);
  const [failed, setFailed] = useState(false);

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

  if (failed || !data?.experiments) return null;
  const rows: FederatedRunSummary[] = data.experiments.runs.filter(
    (r) => r.partition === "iid" && !r.key.endsWith("nosecagg")
  );

  return (
    <section className="card" style={{ marginBottom: 16 }} aria-label="Federated LightGBM results">
      <h2 className="section-title" style={{ margin: 0 }}>
        <ShieldCheck size={16} aria-hidden="true" />
        Federated LightGBM via Flower + SecAgg+ + Differential Privacy
      </h2>
      <p className="muted-text" style={{ marginTop: 4 }}>
        Clients share only clipped, noised gradient histograms, masked by Flower SecAgg+. Headline privacy level: ε ={" "}
        {data.experiments.headline_epsilon}, δ = 1e-5.
      </p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Dataset</th>
              <th scope="col">Task</th>
              <th scope="col">ε</th>
              <th scope="col">Accuracy</th>
              <th scope="col">Attack F1 / Macro F1</th>
              <th scope="col">ROC-AUC</th>
              <th scope="col">Model (KB)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key}>
                <td>{DATASET_NAMES[r.dataset] ?? r.dataset}</td>
                <td>{r.task}</td>
                <td className="mono">{epsLabel(r.epsilon)}</td>
                <td className="mono">{pct(r.accuracy)}</td>
                <td className="mono">{pct(r.task === "binary" ? r.f1 : r.macro_f1)}</td>
                <td className="mono">{typeof r.roc_auc === "number" ? r.roc_auc.toFixed(4) : "N/A"}</td>
                <td className="mono">{r.model_file_kb.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
