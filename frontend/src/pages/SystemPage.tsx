/**
 * PURPOSE: Shows how busy the backend computer is, and whether all 30 models are loaded.
 * HOW:     Asks GET /monitoring/system every 3 seconds. The backend reads the numbers with psutil.
 */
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
import { MODEL_KINDS, modelIdFor, type ModelKind } from "../models";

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
        <Stat name="Models ready" value={health ? count(loadedModels.length) : "N/A"} />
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
        title="Models"
        description="Every dataset has the same five kinds of model. Each kind has one model that answers Normal or Attack, and one that names the attack type."
      >
        <div className="table-wrap">
          <table className="attack-table">
            <thead>
              <tr>
                <th scope="col">Kind of model</th>
                {DATASETS.map(({ id }) => (
                  <th key={id} scope="col">
                    <DatasetTag id={id} />
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(Object.keys(MODEL_KINDS) as ModelKind[]).map((kind) => (
                <tr key={kind}>
                  <td>
                    <strong>{MODEL_KINDS[kind].name}</strong>
                    <br />
                    <small>{MODEL_KINDS[kind].purpose}</small>
                  </td>
                  {DATASETS.map(({ id }) => {
                    const ready = (["binary", "multiclass"] as const).filter((task) =>
                      loadedModels.includes(modelIdFor(id, task, kind))
                    ).length;
                    return <td key={id}>{ready === 2 ? "Both ready" : `${ready} of 2 ready`}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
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
