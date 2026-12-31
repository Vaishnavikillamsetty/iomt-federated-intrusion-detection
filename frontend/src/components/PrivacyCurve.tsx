/**
 * PURPOSE: Shows how the score changes when the privacy noise gets weaker, for all three datasets.
 * HOW:     The buttons choose the question (attack or not, or which type) and how records are divided.
 */
import { useState } from "react";

import type { DashboardDataset, Partition } from "../api/types";
import { datasetInfo } from "../datasets";
import { epsilonLabel } from "../format";
import { MultiLineChart } from "./charts/MultiLineChart";
import { Panel } from "./Panel";
import { Segmented } from "./Segmented";

export function PrivacyCurve({ datasets }: { datasets: DashboardDataset[] }) {
  const [score, setScore] = useState<"attack_f1" | "macro_f1">("attack_f1");
  const [partition, setPartition] = useState<Partition>("iid");

  return (
    <Panel
      title="What privacy costs"
      description="A smaller ε (epsilon) means more noise and stronger privacy. The main model uses ε = 10."
    >
      <div className="btn-row">
        <Segmented
          label="Score"
          value={score}
          onChange={setScore}
          options={[
            { value: "attack_f1", label: "Normal or attack" },
            { value: "macro_f1", label: "Name the attack type" },
          ]}
        />
        <Segmented
          label="How records are divided between gateways"
          value={partition}
          onChange={setPartition}
          options={[
            { value: "iid", label: "Same mix per gateway" },
            { value: "non_iid", label: "Different mix" },
          ]}
        />
      </div>
      <MultiLineChart
        key={`${score}-${partition}`}
        label={score === "attack_f1" ? "Attack F1 score by privacy level" : "Macro F1 score by privacy level"}
        xLabels={datasets[0].privacy[partition].map((point) => epsilonLabel(point.epsilon))}
        series={datasets.map((dataset) => ({
          name: datasetInfo(dataset.dataset_id).name,
          color: datasetInfo(dataset.dataset_id).color,
          values: dataset.privacy[partition].map((point) => point[score]),
        }))}
      />
    </Panel>
  );
}
