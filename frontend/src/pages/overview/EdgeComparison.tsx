import { useState } from "react";

import type { DashboardDataset, DatasetId, EdgeMeasurement } from "../../api/types";
import { BarList } from "../../components/charts/BarList";
import { DatasetTag } from "../../components/DatasetTag";
import { Panel } from "../../components/Panel";
import { Segmented } from "../../components/Segmented";
import { DATASETS } from "../../datasets";
import { fileSize, percent } from "../../format";

const METHOD_NAMES: Record<string, string> = {
  "FedLGBM (SecAgg+ + DP eps=10)": "Ours, with privacy noise",
  "FedLGBM (SecAgg+, no DP)": "Ours, without noise",
  "Fed-XGBoost": "XGBoost",
  "Fed-RandomForest": "Random forest",
  "Fed-ExtraTrees": "Extra trees",
  "Fed-DecisionTree": "Decision tree",
};

/** Model size, speed and score of our method and of other tree models. */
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
      note="This test trained the models again. Privacy noise is random, so the F1 score differs a little from the cards above."
    >
      {measured.length === 0 ? (
        <p className="muted-text">Not measured yet. Run: python benchmarks/federated_efficiency.py --dataset {selected}</p>
      ) : (
        <div className="three-columns" key={selected}>
          <div>
            <h4>Model size, smaller is better</h4>
            <BarList label="Model size" items={bars((row) => row.model_size_kb, fileSize)} />
          </div>
          <div>
            <h4>Time for one record, shorter is better</h4>
            <BarList label="Time for one record" items={bars((row) => row.latency_ms, (ms) => `${ms.toFixed(2)} ms`)} />
          </div>
          <div>
            <h4>Attack F1 score, higher is better</h4>
            <BarList label="Attack F1 score" max={1} items={bars((row) => row.attack_f1, (f1) => percent(f1))} />
          </div>
        </div>
      )}
    </Panel>
  );
}
