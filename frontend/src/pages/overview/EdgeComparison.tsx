/**
 * PURPOSE: Compares the size and speed of our model with other tree models.
 * WHY:     A hospital gateway is a small computer, so a small and fast model matters.
 */
import { useState } from "react";

import type { DashboardDataset, DatasetId, EdgeMeasurement } from "../../api/types";
import { BarList } from "../../components/charts/BarList";
import { DatasetTag } from "../../components/DatasetTag";
import { Panel } from "../../components/Panel";
import { Segmented } from "../../components/Segmented";
import { DATASETS } from "../../datasets";
import { fileSize } from "../../format";

const METHOD_NAMES: Record<string, string> = {
  "FedLGBM (SecAgg+ + DP eps=10)": "Ours, with privacy noise",
  "FedLGBM (SecAgg+, no DP)": "Ours, without noise",
  "Fed-XGBoost": "XGBoost",
  "Fed-RandomForest": "Random forest",
  "Fed-ExtraTrees": "Extra trees",
  "Fed-DecisionTree": "Decision tree",
};

export function EdgeComparison({ datasets }: { datasets: DashboardDataset[] }) {
  const [selected, setSelected] = useState<DatasetId>(datasets[0].dataset_id);
  const measured = datasets.find((item) => item.dataset_id === selected)?.edge ?? [];

  const bars = (value: (row: EdgeMeasurement) => number, text: (value: number) => string) =>
    measured.map((row) => ({
      label: METHOD_NAMES[row.method] ?? row.method,
      value: value(row),
      text: text(value(row)),
      color: row.method.startsWith("FedLGBM") ? "var(--data-ours)" : "var(--data-neutral)",
    }));

  return (
    <Panel
      title="Is it small and fast enough for a gateway?"
      description="Our LightGBM model against other tree models, all trained by three gateways and measured on one processor core."
      actions={
        <Segmented
          label="Dataset for the size and speed test"
          value={selected}
          onChange={setSelected}
          options={DATASETS.map(({ id }) => ({ value: id, label: <DatasetTag id={id} /> }))}
        />
      }
    >
        <div className="two-columns" key={selected}>
          <div>
            <h4>Model size, smaller is better</h4>
            <BarList label="Model size" items={bars((row) => row.model_size_kb, fileSize)} />
          </div>
          <div>
            <h4>Time for one record, shorter is better</h4>
            <BarList label="Time for one record" items={bars((row) => row.latency_ms, (ms) => `${ms.toFixed(2)} ms`)} />
          </div>
        </div>
    </Panel>
  );
}
