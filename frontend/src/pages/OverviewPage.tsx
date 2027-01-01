/**
 * PURPOSE: The first page after signing in: how good is the system on all three datasets?
 * HOW:     All numbers come from one request, GET /metrics/dashboard. The page has five parts:
 *          1. a card per dataset  2. how the system works, next to the scores
 *          3. the attacks of the abstract  4. one dataset in detail  5. size and speed
 */
import { FlaskConical, Radio } from "lucide-react";

import { ColumnChart } from "../components/charts/ColumnChart";
import { LoadState } from "../components/LoadState";
import { PageIntro } from "../components/PageIntro";
import { Panel } from "../components/Panel";
import { useAuth } from "../context/AuthContext";
import { useRouter } from "../context/RouterContext";
import { datasetInfo } from "../datasets";
import { useDashboard } from "../hooks/useDashboard";
import { AttackCoverage } from "./overview/AttackCoverage";
import { DatasetCard } from "./overview/DatasetCard";
import { DatasetDetail } from "./overview/DatasetDetail";
import { EdgeComparison } from "./overview/EdgeComparison";
import { FederatedFlow } from "./overview/FederatedFlow";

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
        The datasets have different features, so each one has its own model. Every score is an average of several
        training runs, tested on records the model never saw, with privacy noise at ε = {data.headline_epsilon}.
      </PageIntro>

      <div className="three-columns">
        {datasets.map((dataset) => (
          <DatasetCard key={dataset.dataset_id} dataset={dataset} />
        ))}
      </div>

      <div className="two-columns">
        <Panel
          title="How the system works"
          note="For this project, Flower simulates the three gateways on one computer."
        >
          <FederatedFlow />
          <ol className="pipeline">
            {STEPS.map(([title, text]) => (
              <li key={title}>
                <strong>{title}</strong>
                <span>{text}</span>
              </li>
            ))}
          </ol>
        </Panel>
        <Panel
          title="Scores side by side, in %"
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
      </div>

      <AttackCoverage attacks={data.attack_vectors} />

      <DatasetDetail datasets={datasets} />

      <EdgeComparison datasets={datasets} />
    </>
  );
}
