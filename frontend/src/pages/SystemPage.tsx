import { useEffect, useState } from "react";

import { apiClient, ApiError } from "../api/client";
import type { HealthResponse, SystemMonitoringResponse } from "../api/types";
import { MultiLineChart } from "../components/charts/MultiLineChart";
import { DatasetTag } from "../components/DatasetTag";
import { ErrorBanner } from "../components/ErrorBanner";
import { PageIntro } from "../components/PageIntro";
import { Panel } from "../components/Panel";
import { DATASETS } from "../datasets";
import { count, percent } from "../format";

const POLL_MS = 3000;
const SAMPLES_SHOWN = 30;

interface Sample {
  time: string;
  cpu: number;
  memory: number;
}

function uptimeText(seconds: number): string {
  const minutes = Math.floor(seconds / 60);
  if (minutes < 1) return `${Math.floor(seconds)} s`;
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

/** The older WUSTL models have no dataset name in their id. */
function modelsOf(datasetId: string, loadedModels: string[]): string[] {
  return loadedModels.filter((id) => (id.includes("__") ? id.startsWith(`${datasetId}__`) : datasetId === "wustl_ehms"));
}

export function SystemPage({ health }: { health: HealthResponse | null }) {
  const [system, setSystem] = useState<SystemMonitoringResponse | null>(null);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let timer = 0;

    const poll = async () => {
      try {
        const next = await apiClient.getSystemMonitoring(controller.signal);
        if (controller.signal.aborted) return;
        setSystem(next);
        setError(null);
        setSamples((previous) => [
          ...previous.slice(1 - SAMPLES_SHOWN),
          {
            time: new Date().toLocaleTimeString([], { hour12: false }),
            cpu: next.cpu_usage_percent / 100,
            memory: next.ram_usage_percent / 100,
          },
        ]);
      } catch (err: unknown) {
        if (controller.signal.aborted) return;
        setError(err instanceof ApiError ? err.detailText : "The backend did not answer.");
      }
      timer = window.setTimeout(poll, POLL_MS);
    };

    void poll();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, []);

  const loadedModels = health?.loaded_models ?? [];

  return (
    <>
      <PageIntro title="The computer that runs the backend">
        These numbers are measured on this computer. They are not from a medical device or a gateway.
      </PageIntro>

      {error && <ErrorBanner title="System numbers could not be loaded" message={error} />}

      <div className="stat-row">
        <Stat name="Processor in use" value={system ? percent(system.cpu_usage_percent / 100) : "N/A"} />
        <Stat
          name="Memory in use"
          value={system ? percent(system.ram_usage_percent / 100) : "N/A"}
          detail={
            system &&
            `${(system.ram_used_mb / 1024).toFixed(1)} of ${(system.ram_total_mb / 1024).toFixed(1)} GB`
          }
        />
        <Stat name="Backend running for" value={system ? uptimeText(system.backend_uptime_seconds) : "N/A"} />
        <Stat name="Models loaded" value={health ? count(loadedModels.length) : "N/A"} />
      </div>

      <Panel title="Processor and memory" description="Measured every 3 seconds while this page is open.">
        {samples.length < 2 ? (
          <p className="muted-text">The graph starts after two measurements.</p>
        ) : (
          <MultiLineChart
            label="Processor and memory in use"
            xLabels={samples.map((sample) => sample.time)}
            series={[
              { name: "Processor", color: "var(--data-wustl)", values: samples.map((sample) => sample.cpu) },
              { name: "Memory", color: "var(--data-neutral)", values: samples.map((sample) => sample.memory) },
            ]}
          />
        )}
      </Panel>

      <Panel
        title="Loaded models"
        description="Every dataset has models that answer Normal or Attack, and models that name the attack type."
      >
        <div className="three-columns">
          {DATASETS.map(({ id }) => {
            const models = modelsOf(id, loadedModels);
            return (
              <div key={id}>
                <h4>
                  <DatasetTag id={id} />
                </h4>
                <p className="muted-text">{models.length === 1 ? "1 model" : `${count(models.length)} models`}</p>
                <details className="details-box">
                  <summary>Show names</summary>
                  <ul className="model-names mono">
                    {models.map((model) => (
                      <li key={model}>{model}</li>
                    ))}
                  </ul>
                </details>
              </div>
            );
          })}
        </div>
      </Panel>
    </>
  );
}

function Stat({ name, value, detail }: { name: string; value: string; detail?: string | null }) {
  return (
    <div className="panel stat">
      <span className="muted-text">{name}</span>
      <strong>{value}</strong>
      {detail && <span className="muted-text">{detail}</span>}
    </div>
  );
}
