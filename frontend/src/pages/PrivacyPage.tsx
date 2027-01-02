/**
 * PURPOSE: Explains how patient data stays private, and what this costs in detection.
 * HOW:     The scores come from the same request as the Overview, GET /metrics/dashboard.
 */
import type { DashboardDataset } from "../api/types";
import { ColumnChart } from "../components/charts/ColumnChart";
import { DatasetTag } from "../components/DatasetTag";
import { LoadState } from "../components/LoadState";
import { PageIntro } from "../components/PageIntro";
import { Panel } from "../components/Panel";
import { NoisePicture, SecureSumPicture, StayHomePicture } from "../components/graphics/PrivacyPictures";
import { PrivacyCurve } from "../components/PrivacyCurve";
import { datasetInfo } from "../datasets";
import { epsilonLabel, percent } from "../format";
import { useDashboard } from "../hooks/useDashboard";

const PROTECTIONS = [
  { title: "Federated learning", Picture: StayHomePicture, text: "The records stay on the gateway. Only sums about them are sent." },
  { title: "Secure aggregation (SecAgg+)", Picture: SecureSumPicture, text: "The server sees only the total of all gateways, not the sums of one gateway." },
  { title: "Differential privacy", Picture: NoisePicture, text: "Each gateway adds random noise, so it is hard to tell whether one record was used." },
];

export function PrivacyPage() {
  const { data, error, reload } = useDashboard();

  if (!data) return <LoadState error={error} onRetry={reload} />;

  const epsilons = data.datasets[0].privacy.iid.map((point) => point.epsilon);

  return (
    <>
      <PageIntro title="How patient data stays private">
        Three protections work together on all three datasets. More privacy means more noise, and noise can hide
        attacks. This page shows how much.
      </PageIntro>

      <div className="three-columns">
        {PROTECTIONS.map(({ title, text, Picture }) => (
          <section key={title} className="panel">
            <Picture />
            <h3>{title}</h3>
            <p className="muted-text">{text}</p>
          </section>
        ))}
      </div>

      <div className="two-columns">
        <PrivacyCurve datasets={data.datasets} />
        <Panel
          title="Does learning without sharing data cost accuracy?"
          description="Attack F1 score of three ways to train, tested on the same records."
          note="On WUSTL the simpler, noisier model does better on new attack bursts. The other two learn more details of the training bursts, and these do not repeat."
        >
          <ColumnChart
            label="Attack F1 score by training method"
            categories={data.datasets.map((dataset) => datasetInfo(dataset.dataset_id).name)}
            series={methodSeries(data.datasets)}
          />
        </Panel>
      </div>

      <Panel
        title="Scores at every privacy level"
        description="Attack F1: Normal or Attack. Macro F1: naming the attack type, where every type counts the same. All gateways have the same mix of records."
        note="WUSTL-EHMS-2020: average of 15 runs with noise and 5 without. ECU-IoHT and CICIoMT2024: average of 3 runs at ε = 10, one run at the other levels."
      >
        <details className="details-box">
          <summary>Show all numbers</summary>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Dataset</th>
                  <th scope="col">Score</th>
                  {epsilons.map((epsilon) => (
                    <th key={epsilon} scope="col">
                      {epsilonLabel(epsilon)}
                      {epsilon === data.headline_epsilon && " (main model)"}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.datasets.flatMap(({ dataset_id, privacy }) =>
                  (["attack_f1", "macro_f1"] as const).map((score) => (
                    <tr key={`${dataset_id}-${score}`}>
                      <td>
                        <DatasetTag id={dataset_id} />
                      </td>
                      <td>{score === "attack_f1" ? "Attack F1" : "Macro F1"}</td>
                      {privacy.iid.map((point) => (
                        <td key={point.epsilon} className="mono">
                          {percent(point[score])}
                        </td>
                      ))}
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </details>
      </Panel>
    </>
  );
}

/** The three columns of each dataset: everything in one place, federated, and federated with noise. */
function methodSeries(datasets: DashboardDataset[]) {
  const f1 = datasets.map((dataset) => dataset.attack_f1_by_method);
  return [
    { name: "All data in one place", color: "var(--data-neutral)", values: f1.map((row) => row.centralized) },
    { name: "Federated", color: "var(--data-ours-dim)", values: f1.map((row) => row.federated) },
    {
      name: "With privacy noise (main model)",
      color: "var(--data-ours)",
      values: f1.map((row) => row.federated_private),
    },
  ];
}
