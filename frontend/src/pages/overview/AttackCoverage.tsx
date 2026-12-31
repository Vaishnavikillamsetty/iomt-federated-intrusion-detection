/**
 * PURPOSE: The three attacks named in the project abstract, compared on every dataset.
 * HOW:     A result below 50% gets a warning colour and one sentence that explains it.
 */
import { TriangleAlert } from "lucide-react";

import type { DashboardResponse } from "../../api/types";
import { DatasetTag } from "../../components/DatasetTag";
import { Panel } from "../../components/Panel";
import { DATASETS, isWeak, SPOOFING_REASON } from "../../datasets";
import { count, percent } from "../../format";

const ATTACK_MEANING: Record<string, string> = {
  DDoS: "Floods a device or gateway with traffic until it stops answering.",
  "Data Injection": "Changes medical values or sends broken messages.",
  "Man-in-the-Middle (MitM)": "Sits between device and server to read or change the traffic.",
};

export function AttackCoverage({ attacks }: { attacks: DashboardResponse["attack_vectors"] }) {
  return (
    <Panel
      title="How many attacks of each kind are found"
      description="The three attacks from the project abstract. Not every dataset contains every attack."
    >
      <div className="table-wrap">
        <table className="attack-table">
          <thead>
            <tr>
              <th scope="col">Attack</th>
              {DATASETS.map((dataset) => (
                <th key={dataset.id} scope="col">
                  <DatasetTag id={dataset.id} />
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {attacks.map(({ attack, results }) => (
              <tr key={attack}>
                <td>
                  <strong>{attack}</strong>
                  <br />
                  <small>{ATTACK_MEANING[attack]}</small>
                </td>
                {DATASETS.map((dataset) => {
                  const result = results[dataset.id];
                  if (!result) {
                    return (
                      <td key={dataset.id} className="not-present">
                        Not in this dataset
                      </td>
                    );
                  }
                  const weak = isWeak(result.detection_rate);
                  return (
                    <td key={dataset.id} className={weak ? "weak-cell" : undefined}>
                      {weak && <TriangleAlert size={15} aria-label="Weak result" />}
                      <strong>{percent(result.detection_rate)}</strong>{" "}
                      <small>of {count(result.test_records)}</small>
                      <div className="bar-track" aria-hidden="true">
                        <span
                          className="bar-fill"
                          style={{
                            width: `${result.detection_rate * 100}%`,
                            background: weak ? "var(--color-warning)" : dataset.color,
                          }}
                        />
                      </div>
                      {weak && <p className="weak-reason">{SPOOFING_REASON}</p>}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}
