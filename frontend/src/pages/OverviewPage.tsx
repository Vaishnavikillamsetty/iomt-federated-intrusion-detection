import { FlaskConical, Radio } from "lucide-react";

import type { DashboardDataset } from "../api/types";
import { ColumnChart } from "../components/charts/ColumnChart";
import { LoadState } from "../components/LoadState";
import { PageIntro } from "../components/PageIntro";
import { Panel } from "../components/Panel";
import { PrivacyCurve } from "../components/PrivacyCurve";
import { useAuth } from "../context/AuthContext";
import { useRouter } from "../context/RouterContext";
import { datasetInfo } from "../datasets";
import { useDashboard } from "../hooks/useDashboard";
import { AttackCoverage } from "./overview/AttackCoverage";
import { DatasetCard } from "./overview/DatasetCard";
import { DatasetDetail } from "./overview/DatasetDetail";
import { EdgeComparison } from "./overview/EdgeComparison";

const STEPS = [
  ["Three gateways keep their records", "Patient and network data never leave the gateway."],
  ["Each gateway sends protected sums", "Noise and secure aggregation hide what a single record adds."],
  ["The Flower server grows the trees", "It builds one LightGBM model for each dataset."],
  ["The model checks new traffic", "Every record is answered with Normal or Attack."],
] as const;

export function OverviewPage() {
  const { data, error, reload } = useDashboard();
  const { role } = useAuth();
  const { navigate } = useRouter();

  if (!data) return <LoadState error={error} onRetry={reload} />;

  const { datasets } = data;
  const names = datasets.map((dataset) => datasetInfo(dataset.dataset_id).name);

  return (
    <>
      <PageIntro
        title="Attack detection on three medical device datasets"
        actions={
          <>
            <button type="button" className="btn btn-primary" onClick={() => navigate("/replay")}>
              <Radio size={15} aria-hidden="true" />
              Play recorded traffic
            </button>
            {role !== "viewer" && (
              <button type="button" className="btn btn-secondary" onClick={() => navigate("/predict")}>
                <FlaskConical size={15} aria-hidden="true" />
                Check a record
              </button>
            )}
          </>
        }
      >
        The datasets have different features, so the same federated method trains one model for each. All scores
        come from test records the models never saw, with privacy noise at ε = {data.headline_epsilon}.
      </PageIntro>

      <div className="three-columns">
        {datasets.map((dataset) => (
          <DatasetCard key={dataset.dataset_id} dataset={dataset} />
        ))}
      </div>

      <Panel
        title="How the system works"
        note="For this project, Flower simulates the three gateways on one computer."
      >
        <ol className="pipeline">
          {STEPS.map(([title, text]) => (
            <li key={title}>
              <strong>{title}</strong>
              <span>{text}</span>
            </li>
          ))}
        </ol>
      </Panel>

      <div className="two-columns">
        <Panel
          title="Scores side by side"
          description="Precision: how many alarms are real. Recall: how many attacks are found. F1 combines both."
        >
          <ColumnChart
            label="Scores of the main model on the three datasets"
            categories={["Accuracy", "Precision", "Recall", "F1 score"]}
            series={datasets.map(({ dataset_id, detector }) => ({
              name: datasetInfo(dataset_id).name,
              color: datasetInfo(dataset_id).color,
              values: [detector.accuracy, detector.precision, detector.recall, detector.f1_score],
            }))}
          />
        </Panel>
        <PrivacyCurve datasets={datasets} />
      </div>

      <AttackCoverage attacks={data.attack_vectors} />

      <DatasetDetail datasets={datasets} />

      <Panel
        title="Does learning without sharing data cost accuracy?"
        description="Attack F1 score when all records are in one place, when the gateways learn together, and when privacy noise is added."
      >
        <ColumnChart label="Attack F1 score by training method" categories={names} series={methodSeries(datasets)} />
      </Panel>

      <EdgeComparison datasets={datasets} />
    </>
  );
}

function methodSeries(datasets: DashboardDataset[]) {
  const f1 = datasets.map((dataset) => dataset.attack_f1_by_method);
  return [
    { name: "All data in one place", color: "var(--data-neutral)", values: f1.map((row) => row.centralized) },
    { name: "Federated", color: "var(--data-ours-dim)", values: f1.map((row) => row.federated) },
    {
      name: "Federated with privacy noise (main model)",
      color: "var(--data-ours)",
      values: f1.map((row) => row.federated_private),
    },
  ];
}
