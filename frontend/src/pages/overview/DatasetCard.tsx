import { ShieldAlert } from "lucide-react";

import type { DashboardDataset } from "../../api/types";
import { ScoreRing } from "../../components/charts/ScoreRing";
import { attackName, datasetInfo } from "../../datasets";
import { count, percent } from "../../format";

/** The most important facts and scores of one dataset. All three cards have the same fields. */
export function DatasetCard({ dataset }: { dataset: DashboardDataset }) {
  const info = datasetInfo(dataset.dataset_id);
  const { detector } = dataset;
  const matrix = detector.confusion_matrix;
  const attacks = matrix.true_positive + matrix.false_negative;
  const normal = matrix.true_negative + matrix.false_positive;
  const weakest = [...dataset.per_attack].sort((a, b) => a.detection_rate - b.detection_rate)[0];

  return (
    <article className="panel dataset-card" style={{ "--dataset-color": info.color } as React.CSSProperties}>
      <h3>{info.name}</h3>
      <p>{info.about}</p>

      <div className="dataset-score">
        <ScoreRing value={detector.f1_score} color={info.color} label={`${info.name} attack F1 score`} />
        <p>
          <strong>Attack F1 score</strong>
          High only if most attacks are found and few alarms are false.
        </p>
      </div>

      <dl className="facts">
        <Fact name="Attacks found" value={`${count(matrix.true_positive)} of ${count(attacks)}`} />
        <Fact name="False alarms" value={`${count(matrix.false_positive)} of ${count(normal)} normal`} />
        <Fact name="Training records" value={count(dataset.train_records)} />
        <Fact name="Features per record" value={count(dataset.num_features)} />
      </dl>

      {weakest && (
        <p className="weak-spot">
          <ShieldAlert size={16} aria-hidden="true" />
          <span>
            Hardest attack: {attackName(weakest.name)}, {percent(weakest.detection_rate, 0)} of{" "}
            {count(weakest.test_records)} found.
          </span>
        </p>
      )}
    </article>
  );
}

function Fact({ name, value }: { name: string; value: string }) {
  return (
    <div>
      <dt>{name}</dt>
      <dd>{value}</dd>
    </div>
  );
}
