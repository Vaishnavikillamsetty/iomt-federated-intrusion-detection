import { useState } from "react";
import { Check, X } from "lucide-react";

import type { DashboardDataset, DatasetId } from "../../api/types";
import { BarList } from "../../components/charts/BarList";
import { DatasetTag } from "../../components/DatasetTag";
import { Panel } from "../../components/Panel";
import { Segmented } from "../../components/Segmented";
import { attackName, DATASETS, datasetInfo } from "../../datasets";
import { count, fileSize, percent } from "../../format";

/** Everything about one dataset. The buttons switch between the three. */
export function DatasetDetail({ datasets }: { datasets: DashboardDataset[] }) {
  const [selected, setSelected] = useState<DatasetId>(datasets[0].dataset_id);
  const dataset = datasets.find((item) => item.dataset_id === selected) ?? datasets[0];
  const info = datasetInfo(dataset.dataset_id);
  const { detector } = dataset;
  const matrix = detector.confusion_matrix;
  const attackShare = dataset.attack_records / dataset.total_records;

  return (
    <Panel
      title="One dataset in detail"
      description={info.recordedFrom}
      actions={
        <Segmented
          label="Dataset"
          value={dataset.dataset_id}
          onChange={setSelected}
          options={DATASETS.map(({ id }) => ({ value: id, label: <DatasetTag id={id} /> }))}
        />
      }
    >
      <div className="two-columns" key={dataset.dataset_id}>
        <div>
          <h4>Attacks found, by type</h4>
          <BarList
            label={`${info.name}: attacks found by type`}
            max={1}
            items={[...dataset.per_attack]
              .sort((a, b) => a.detection_rate - b.detection_rate)
              .map((attack) => ({
                label: attackName(attack.name),
                value: attack.detection_rate,
                text: percent(attack.detection_rate),
                detail: `${count(attack.test_records)} test records`,
                color: info.color,
              }))}
          />
        </div>

        <div style={{ display: "grid", gap: 24, alignContent: "start" }}>
          <div>
            <h4>Answers on {count(dataset.test_records)} unseen test records</h4>
            <div className="answers">
              <Answer good label="Attacks found" value={matrix.true_positive} />
              <Answer label="Attacks missed" value={matrix.false_negative} />
              <Answer label="False alarms" value={matrix.false_positive} />
              <Answer good label="Normal, correctly passed" value={matrix.true_negative} />
            </div>
          </div>

          <div>
            <h4>All {count(dataset.total_records)} records of the dataset</h4>
            <BarList
              label={`${info.name}: normal and attack records`}
              max={1}
              items={[
                { label: "Normal", value: 1 - attackShare, text: percent(1 - attackShare), color: "var(--data-neutral)" },
                { label: "Attack", value: attackShare, text: percent(attackShare), color: info.color },
              ]}
            />
          </div>

          <div>
            <h4>Scores of the main model</h4>
            <dl className="facts">
              {(
                [
                  ["Accuracy", percent(detector.accuracy, 2)],
                  ["Precision", percent(detector.precision, 2)],
                  ["Recall", percent(detector.recall, 2)],
                  ["ROC-AUC", detector.roc_auc.toFixed(4)],
                  ["Model file", fileSize(detector.model_file_kb)],
                ] as const
              ).map(([name, value]) => (
                <div key={name}>
                  <dt>{name}</dt>
                  <dd>{value}</dd>
                </div>
              ))}
            </dl>
          </div>
        </div>
      </div>
    </Panel>
  );
}

function Answer({ label, value, good = false }: { label: string; value: number; good?: boolean }) {
  return (
    <div className={good ? "right" : "wrong"}>
      <strong>{count(value)}</strong>
      <span>
        {good ? <Check size={14} aria-hidden="true" /> : <X size={14} aria-hidden="true" />}
        {label}
      </span>
    </div>
  );
}
