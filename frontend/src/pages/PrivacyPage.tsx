import { useEffect, useState } from "react";

import { apiClient } from "../api/client";
import type { GroupedSplitSummary } from "../api/types";
import { DatasetTag } from "../components/DatasetTag";
import { LoadState } from "../components/LoadState";
import { PageIntro } from "../components/PageIntro";
import { Panel } from "../components/Panel";
import { PrivacyCurve } from "../components/PrivacyCurve";
import { epsilonLabel, percent } from "../format";
import { useDashboard } from "../hooks/useDashboard";

const PROTECTIONS = [
  ["Federated learning", "The records stay on the gateway. Only sums about them are sent."],
  ["Secure aggregation (SecAgg+)", "The server sees only the total of all gateways, not the sums of one gateway."],
  ["Differential privacy", "Each gateway adds random noise, so it is hard to tell whether one record was used."],
] as const;

export function PrivacyPage() {
  const { data, error, reload } = useDashboard();
  const [grouped, setGrouped] = useState<Record<string, GroupedSplitSummary> | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .getMetricsFederated(controller.signal)
      .then((response) => setGrouped(response.grouped_split?.summary ?? null))
      .catch(() => {
        // The page is complete without this extra test.
      });
    return () => controller.abort();
  }, []);

  if (!data) return <LoadState error={error} onRetry={reload} />;

  const epsilons = data.datasets[0].privacy.iid.map((point) => point.epsilon);

  return (
    <>
      <PageIntro title="How patient data stays private">
        Three protections work together on all three datasets. More privacy means more noise, and noise can hide
        attacks. This page shows how much.
      </PageIntro>

      <div className="three-columns">
        {PROTECTIONS.map(([title, text]) => (
          <section key={title} className="panel">
            <h3>{title}</h3>
            <p className="muted-text">{text}</p>
          </section>
        ))}
      </div>

      <PrivacyCurve datasets={data.datasets} />

      <Panel
        title="Scores at every privacy level"
        description="Attack F1: Normal or Attack. Macro F1: naming the attack type, where every type counts the same. All gateways have the same mix of records."
      >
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
      </Panel>

      {grouped && (
        <Panel
          title="A harder test for WUSTL-EHMS-2020"
          description="WUSTL is split record by record, so one attack burst can be in training and in testing. Here a whole burst is only in one of them. The other two datasets are already split by time window or by recording."
        >
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Privacy</th>
                  <th scope="col">Attack F1 (average of 5 tests)</th>
                  <th scope="col">Lowest to highest</th>
                  <th scope="col">Spoofing found</th>
                  <th scope="col">Data alteration found</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(grouped).map(([epsilon, result]) => (
                  <tr key={epsilon}>
                    <td>{epsilonLabel(epsilon)}</td>
                    <td className="mono">{percent(result.attack_f1_mean)}</td>
                    <td className="mono">
                      {percent(result.attack_f1_min_fold)} to {percent(result.attack_f1_max_fold)}
                    </td>
                    <td className="mono">{percent(result.spoofing_detection_mean)}</td>
                    <td className="mono">{percent(result.data_alteration_detection_mean)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
    </>
  );
}
