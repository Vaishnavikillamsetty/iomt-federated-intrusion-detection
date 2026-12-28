import { useEffect, useState } from "react";
import { ShieldCheck } from "lucide-react";
import { apiClient } from "../api/client";
import type { FederatedLightGBMResponse, FederatedRunSummary } from "../api/types";

const DATASET_NAMES: Record<string, string> = {
  wustl_ehms: "WUSTL-EHMS-2020",
  ecu_ioht: "ECU-IoHT",
  ciciomt2024: "CICIoMT2024",
};

interface GroupedSplitSummary {
  attack_f1_mean: number;
  attack_f1_min_fold: number;
  attack_f1_max_fold: number;
  spoofing_detection_mean: number;
  data_alteration_detection_mean: number;
}

type FederatedResponseWithGroupedSplit = FederatedLightGBMResponse & {
  grouped_split?: { summary: Record<string, GroupedSplitSummary> } | null;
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
  const [data, setData] = useState<FederatedResponseWithGroupedSplit | null>(null);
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

  const grouped = data.grouped_split?.summary;
  const rowSplitF1 = (eps: string) =>
    rows.find((r) => r.dataset === "wustl_ehms" && r.task === "binary" && r.epsilon === eps && r.key.endsWith("__seed42"))?.f1;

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
      {grouped ? (
        <>
          <h3 className="section-title" style={{ marginTop: 16 }}>
            WUSTL-EHMS-2020: harder test with whole attack bursts kept apart
          </h3>
          <p className="muted-text" style={{ marginTop: 4 }}>
            The table above splits the data row by row, so rows of one attack burst can be in both training and testing.
            Here each burst is only in one of them (5 folds). Expect real use to be closer to these scores.
          </p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">ε</th>
                  <th scope="col">Attack F1, row split</th>
                  <th scope="col">Attack F1, bursts kept apart</th>
                  <th scope="col">Lowest to highest fold</th>
                  <th scope="col">Spoofing found</th>
                  <th scope="col">Data Alteration found</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(grouped).map(([eps, g]) => (
                  <tr key={eps}>
                    <td className="mono">{epsLabel(eps)}</td>
                    <td className="mono">{pct(rowSplitF1(eps))}</td>
                    <td className="mono">{pct(g.attack_f1_mean)}</td>
                    <td className="mono">
                      {pct(g.attack_f1_min_fold)} to {pct(g.attack_f1_max_fold)}
                    </td>
                    <td className="mono">{pct(g.spoofing_detection_mean)}</td>
                    <td className="mono">{pct(g.data_alteration_detection_mean)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : null}
    </section>
  );
}
