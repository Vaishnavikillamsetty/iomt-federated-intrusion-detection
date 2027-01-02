/**
 * PURPOSE: Everything about one dataset. The buttons switch between the three.
 * WHY:     The cards at the top show only the main score. Here you see every attack type, and how
 *          often the model was right or wrong.
 */
import { useState } from "react";
import { Check, X } from "lucide-react";

import type { DashboardDataset, DatasetId } from "../../api/types";
import { BarList } from "../../components/charts/BarList";
import { DatasetTag } from "../../components/DatasetTag";
import { Panel } from "../../components/Panel";
import { Segmented } from "../../components/Segmented";
import { attackName, DATASETS, datasetInfo, isWeak } from "../../datasets";
import { count, percent } from "../../format";

export function DatasetDetail({ datasets }: { datasets: DashboardDataset[] }) {
  const [selected, setSelected] = useState<DatasetId>(datasets[0].dataset_id);
  const dataset = datasets.find((item) => item.dataset_id === selected) ?? datasets[0];
  const info = datasetInfo(dataset.dataset_id);
  const { detector } = dataset;
  const matrix = detector.confusion_matrix;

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
      note={
        <>
          Trained on {count(dataset.train_records)} other records. {info.testMethod} The numbers are the average of {detector.runs} runs. Their F1 score was between{" "}
          {percent(detector.lowest)} and {percent(detector.highest)}.
        </>
      }
    >
      {/* The key makes React build this part again, so the bars grow again after a switch. */}
      <div className="detail-rows" key={dataset.dataset_id}>
        <div>
          <h4>Answers on {count(dataset.test_records)} test records</h4>
          <div className="answers">
            <AnswerBar
              title="Real attacks"
              color={info.color}
              right={{ label: "found", value: matrix.true_positive }}
              wrong={{ label: "missed", value: matrix.false_negative }}
            />
            <AnswerBar
              title="Normal records"
              color={info.color}
              right={{ label: "correctly passed", value: matrix.true_negative }}
              wrong={{ label: "false alarms", value: matrix.false_positive }}
            />
          </div>
        </div>
        <div>
          <h4>Attacks found, by type</h4>
          <BarList
            wide
            label={`${info.name}: attacks found by type`}
            max={1}
            items={[...dataset.per_attack]
              .sort((a, b) => a.detection_rate - b.detection_rate)
              .map((attack) => ({
                label: attackName(attack.name),
                value: attack.detection_rate,
                text: percent(attack.detection_rate),
                detail: `${count(attack.test_records)} test records`,
                color: isWeak(attack.detection_rate) ? "var(--color-warning)" : info.color,
              }))}
          />
        </div>
      </div>
    </Panel>
  );
}

interface Part {
  label: string;
  value: number;
}

/** One bar, divided into right and wrong answers. The length of each part is its real share. */
function AnswerBar({ title, color, right, wrong }: { title: string; color: string; right: Part; wrong: Part }) {
  return (
    <div className="answer-row">
      <strong>{title}</strong>
      <div className="answer-bar" aria-hidden="true">
        <span style={{ flexGrow: right.value, background: color }} />
        <span style={{ flexGrow: wrong.value, background: "var(--color-warning)" }} />
      </div>
      <div className="answer-numbers">
        <span>
          <Check size={15} aria-hidden="true" />
          <b>{count(right.value)}</b> {right.label}
        </span>
        <span>
          <X size={15} aria-hidden="true" />
          <b>{count(wrong.value)}</b> {wrong.label}
        </span>
      </div>
    </div>
  );
}
