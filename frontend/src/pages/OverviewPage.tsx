import { Fragment, useEffect, useState } from "react";
import { Activity, Database, Radio, ShieldCheck, Target } from "lucide-react";
import { apiClient } from "../api/client";
import type { FederatedLightGBMResponse, FederatedRunSummary, HealthResponse } from "../api/types";
import { PageGuide } from "../components/PageGuide";
import { CODE_MAP, DATASETS, GLOSSARY, PROJECT_TITLE } from "../content/projectInfo";
import { useRouter } from "../context/RouterContext";

interface OverviewPageProps {
  health: HealthResponse | null;
  healthError: string | null;
  healthChecking?: boolean;
  onRetryHealth?: () => void;
}

const DATASET_NAMES: Record<string, string> = {
  wustl_ehms: "WUSTL-EHMS-2020",
  ecu_ioht: "ECU-IoHT",
  ciciomt2024: "CICIoMT2024",
};
const DATASET_ORDER = ["wustl_ehms", "ecu_ioht", "ciciomt2024"];
const ABSTRACT_ATTACKS = ["DDoS", "Data Injection", "Man-in-the-Middle (MitM)"] as const;

interface AttackCell {
  test_records: number;
  detection_rate: number;
  labels: string[];
}
type AttackTable = Record<string, Record<string, AttackCell | string>>;

interface EdgeMethod {
  global_model_size_kb?: number;
  model_load_ram_mb?: number;
  latency_1_record_p50_ms?: number;
  client_train_memory_overhead_mb_mean?: number;
  client_uploaded_kb_mean?: number;
  attack_f1?: number;
  fits_512mb_edge_budget?: boolean;
}

function pct(v: number | null | undefined, digits = 1): string {
  return typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(digits)}%` : "N/A";
}

function num(v: number | undefined, digits: number, unit: string): string {
  return typeof v === "number" && Number.isFinite(v) ? `${v.toFixed(digits)} ${unit}` : "N/A";
}

function AttackRateCell({ cell }: { cell: AttackCell | string | undefined }) {
  if (cell === undefined) return <td className="muted-text">N/A</td>;
  if (typeof cell === "string") {
    return <td className="muted-text">Not in this dataset</td>;
  }
  const rate = cell.detection_rate;
  const cls = rate >= 0.9 ? "badge-normal" : rate >= 0.6 ? "badge-warn" : "badge-attack";
  return (
    <td title={`${cell.test_records.toLocaleString()} test records. Labels: ${cell.labels.join(", ")}`}>
      <span className={`badge ${cls} mono`}>{pct(rate)}</span>
      <span className="muted-text" style={{ marginLeft: 6, fontSize: 12 }}>
        of {cell.test_records.toLocaleString()}
      </span>
    </td>
  );
}

export function OverviewPage({ health, healthError, healthChecking = false, onRetryHealth }: OverviewPageProps) {
  const { navigate } = useRouter();
  const [fed, setFed] = useState<FederatedLightGBMResponse | null>(null);
  const [fedFailed, setFedFailed] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    apiClient
      .getMetricsFederated(ctrl.signal)
      .then((res) => {
        if (!ctrl.signal.aborted) setFed(res);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setFedFailed(true);
      });
    return () => ctrl.abort();
  }, []);

  const experiments = fed?.experiments ?? null;
  const headlineEps = experiments?.headline_epsilon ?? "10";
  const attacksDp = (experiments?.abstract_attack_vectors_at_headline_epsilon ?? null) as AttackTable | null;
  const attacksNoDp = (experiments?.abstract_attack_vectors_without_dp ?? null) as AttackTable | null;

  const mainRuns: FederatedRunSummary[] = (experiments?.runs ?? [])
    .filter(
      (r) =>
        r.partition === "iid" &&
        r.epsilon === headlineEps &&
        !r.key.endsWith("nosecagg") &&
        (r.seed === undefined || r.seed === 42)
    )
    .sort(
      (a, b) =>
        DATASET_ORDER.indexOf(a.dataset) - DATASET_ORDER.indexOf(b.dataset) ||
        a.task.localeCompare(b.task)
    );

  const edgeMethods = ((fed?.edge_efficiency as { methods?: Record<string, EdgeMethod> } | null)?.methods ??
    {}) as Record<string, EdgeMethod>;
  const edgeRows = Object.entries(edgeMethods);

  return (
    <>
      <PageGuide
        summary="Start here. This page explains the whole project in one place: what problem it solves, how the federated learning works, which datasets are used, and how well the attacks named in the abstract are detected."
        points={[
          "Read the numbered boxes in “How the system works” from left to right. That is the full flow of the project.",
          "The dataset cards say where each dataset comes from, what is inside it and why we use it.",
          "The attack table answers the abstract directly: DDoS, Data Injection and Man-in-the-Middle (MitM).",
          "Short forms (IDS, DP, SecAgg+, ε and so on) are explained at the bottom of this page.",
        ]}
        code={CODE_MAP.overview}
      />

      <section className="card" aria-label="Project summary">
        <p className="kpi-label">Project</p>
        <h2 className="section-title" style={{ fontSize: 19, margin: "4px 0 8px" }}>
          {PROJECT_TITLE}
        </h2>
        <p style={{ margin: 0, fontSize: 14.5, lineHeight: 1.65, maxWidth: 1050 }}>
          Hospitals use many connected medical devices (the Internet of Medical Things, IoMT). Attackers can flood
          them (DDoS), change their readings (Data Injection) or sit between devices and the server (Man-in-the-Middle).
          This project builds an <b>Intrusion Detection System (IDS)</b> that spots these attacks. Each hospital edge
          gateway trains a <b>LightGBM</b> model on its own traffic, and the <b>Flower</b> framework combines them into
          one shared model. Patient data never leaves the gateway. Only model updates are sent, and they are protected
          with <b>Secure Aggregation (SecAgg+)</b> and <b>Differential Privacy (DP)</b>.
        </p>
      </section>

      <section className="card" aria-label="How the system works">
        <h2 className="section-title">How the system works</h2>
        <div className="flow-steps">
          <div className="flow-step">
            <strong>Data stays at each gateway</strong>
            The training data is split between 3 simulated hospital edge gateways. No gateway sees another one’s data.
          </div>
          <div className="flow-step">
            <strong>Local LightGBM work</strong>
            Each gateway works out how its data would grow the next LightGBM tree (gradient histograms).
          </div>
          <div className="flow-step">
            <strong>Privacy added</strong>
            The gateway adds random DP noise to its update, then masks it with SecAgg+ before sending it.
          </div>
          <div className="flow-step">
            <strong>Flower server combines</strong>
            The Flower server only sees the sum of all updates. It picks the best split and grows the shared tree.
          </div>
          <div className="flow-step">
            <strong>Shared model sent back</strong>
            After all rounds, every gateway gets the same small LightGBM model (about 44 KB).
          </div>
          <div className="flow-step">
            <strong>Real-time detection</strong>
            Traffic is checked record by record as it arrives, and an alert is raised when an attack is predicted.
          </div>
        </div>
      </section>

      <div className="grid-kpi">
        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">Backend</p>
            <Activity size={14} className="brand-accent" aria-hidden="true" />
          </div>
          {healthError ? (
            <div className="btn-row">
              <span className="badge badge-attack">Offline</span>
              {onRetryHealth && (
                <button type="button" className="btn btn-secondary" disabled={healthChecking} onClick={onRetryHealth}>
                  {healthChecking ? "Retrying..." : "Try again"}
                </button>
              )}
            </div>
          ) : health?.models_loaded ? (
            <span className="badge badge-normal">Online</span>
          ) : (
            <span className="badge badge-warn">Starting</span>
          )}
          <p className="muted-text">
            {health ? `${health.loaded_models.length} trained models loaded` : healthError ?? "Checking..."}
          </p>
        </div>
        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">Gateways (clients)</p>
            <Radio size={14} className="brand-accent" aria-hidden="true" />
          </div>
          <p className="kpi-value mono">3</p>
          <p className="muted-text">Simulated hospital edge gateways in Flower</p>
        </div>
        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">Privacy setting used</p>
            <ShieldCheck size={14} className="brand-accent" aria-hidden="true" />
          </div>
          <p className="kpi-value mono">ε = {headlineEps}</p>
          <p className="muted-text">Differential Privacy budget, with SecAgg+ on every round</p>
        </div>
        <div className="card">
          <div className="card-header-row">
            <p className="kpi-label">Datasets</p>
            <Database size={14} className="brand-accent" aria-hidden="true" />
          </div>
          <p className="kpi-value mono">3</p>
          <p className="muted-text">1 main dataset and 2 for cross-domain validation</p>
        </div>
      </div>

      <section className="card" aria-label="Datasets used">
        <h2 className="section-title">Datasets used in this project</h2>
        <p className="muted-text" style={{ marginBottom: 10 }}>
          The abstract names WUSTL-EHMS-2020 as the main dataset and ECU-IoHT and CICIoMT2024 for cross-domain
          validation (checking that the same method works on other hospital networks).
        </p>
        <div className="dataset-cards">
          {DATASETS.map((d) => (
            <article key={d.id} className="card dataset-card" style={{ display: "grid", gap: 8 }}>
              <div className="card-header-row">
                <h3>{d.name}</h3>
                <span className={`badge ${d.role === "Main dataset" ? "badge-info" : "badge-neutral"}`}>{d.role}</span>
              </div>
              <p className="muted-text">{d.fullName}</p>
              <p>{d.whatItIs}</p>
              <dl className="dataset-facts">
                <dt>Size</dt>
                <dd>{d.records}</dd>
                <dt>Features used</dt>
                <dd>
                  {d.featuresUsed} ({d.featureKinds})
                </dd>
                <dt>Used for</dt>
                <dd>{d.usedFor}</dd>
                <dt>File</dt>
                <dd className="mono" style={{ fontSize: 12 }}>
                  {d.rawLocation}
                </dd>
              </dl>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Class in the data</th>
                      <th scope="col">Records</th>
                      <th scope="col">Abstract attack</th>
                    </tr>
                  </thead>
                  <tbody>
                    {d.classes.map((c) => (
                      <tr key={c.label}>
                        <td style={{ whiteSpace: "normal" }}>{c.label}</td>
                        <td className="mono">{c.count}</td>
                        <td>{c.abstractAttack ? <span className="badge badge-warn">{c.abstractAttack}</span> : "-"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="card" aria-label="Attack detection">
        <h2 className="section-title">
          <Target size={16} aria-hidden="true" />
          Detection of the attacks named in the abstract
        </h2>
        <p className="muted-text" style={{ marginBottom: 8 }}>
          Detection rate = how many attack records in the test data the federated LightGBM model caught. Each dataset
          only contains some of the attack types, so “Not in this dataset” is expected. Hover a number to see which
          labels it covers.
        </p>
        {fedFailed && <p className="muted-text">Could not load the results from the backend.</p>}
        {attacksDp && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Attack (from the abstract)</th>
                  <th scope="col">Privacy</th>
                  {DATASET_ORDER.map((id) => (
                    <th key={id} scope="col">
                      {DATASET_NAMES[id]}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {ABSTRACT_ATTACKS.map((atk) => (
                  <Fragment key={atk}>
                    <tr>
                      <td rowSpan={attacksNoDp ? 2 : 1}>
                        <b>{atk === "DDoS" ? "DDoS (flooding)" : atk}</b>
                      </td>
                      <td>With DP (ε = {headlineEps})</td>
                      {DATASET_ORDER.map((id) => (
                        <AttackRateCell key={id} cell={attacksDp[atk]?.[id]} />
                      ))}
                    </tr>
                    {attacksNoDp && (
                      <tr>
                        <td className="muted-text">Without DP</td>
                        {DATASET_ORDER.map((id) => (
                          <AttackRateCell key={id} cell={attacksNoDp[atk]?.[id]} />
                        ))}
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="muted-text" style={{ marginTop: 8 }}>
          Weak spot, said honestly: on WUSTL-EHMS-2020 most spoofing (MitM) records look exactly like normal traffic,
          so with DP noise the model catches few of them. ECU-IoHT and CICIoMT2024 show MitM can be detected well
          when the traffic carries the signs of it.
        </p>
      </section>

      <section className="card" aria-label="Main results">
        <h2 className="section-title">Main results: federated LightGBM with SecAgg+ and DP (ε = {headlineEps})</h2>
        <p className="muted-text" style={{ marginBottom: 8 }}>
          Binary = attack or normal. Multiclass = which type of attack. For binary we show the Attack F1 score, for
          multiclass the average F1 over all classes (macro F1).
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Dataset</th>
                <th scope="col">Task</th>
                <th scope="col">Accuracy</th>
                <th scope="col">F1</th>
                <th scope="col">ROC-AUC</th>
                <th scope="col">Model size</th>
              </tr>
            </thead>
            <tbody>
              {mainRuns.map((r) => (
                <tr key={r.key}>
                  <td>{DATASET_NAMES[r.dataset] ?? r.dataset}</td>
                  <td>{r.task === "binary" ? "Binary (attack or normal)" : "Multiclass (attack type)"}</td>
                  <td className="mono">{pct(r.accuracy, 2)}</td>
                  <td className="mono">{pct(r.task === "binary" ? r.f1 : r.macro_f1, 2)}</td>
                  <td className="mono">{typeof r.roc_auc === "number" ? r.roc_auc.toFixed(3) : "N/A"}</td>
                  <td className="mono">{r.model_file_kb.toFixed(0)} KB</td>
                </tr>
              ))}
              {mainRuns.length === 0 && (
                <tr>
                  <td colSpan={6} className="muted-text">
                    No results loaded.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <div className="btn-row" style={{ marginTop: 10 }}>
          <button type="button" className="btn btn-secondary" onClick={() => navigate("/privacy")}>
            See all privacy levels
          </button>
          <button type="button" className="btn btn-secondary" onClick={() => navigate("/results")}>
            See detailed results
          </button>
        </div>
      </section>

      {edgeRows.length > 0 && (
        <section className="card" aria-label="Edge gateway check">
          <h2 className="section-title">Does it fit on an edge gateway? (WUSTL-EHMS-2020, 1 CPU core, 512 MB limit)</h2>
          <p className="muted-text" style={{ marginBottom: 8 }}>
            The abstract says the method uses less memory and is faster than standard tree models. These numbers were
            measured on one CPU core. Lower is better for size, memory and time.
          </p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Model size</th>
                  <th scope="col">Memory to load model</th>
                  <th scope="col">Time per record</th>
                  <th scope="col">Training memory per gateway</th>
                  <th scope="col">Attack F1</th>
                  <th scope="col">Fits 512 MB</th>
                </tr>
              </thead>
              <tbody>
                {edgeRows.map(([name, m]) => (
                  <tr key={name} style={name.startsWith("FedLGBM") ? { background: "var(--color-info-bg)" } : undefined}>
                    <td>{name.replace("FedLGBM", "Federated LightGBM").replace("Fed-", "Federated ")}</td>
                    <td className="mono">{num(m.global_model_size_kb, 0, "KB")}</td>
                    <td className="mono">{num(m.model_load_ram_mb, 1, "MB")}</td>
                    <td className="mono">{num(m.latency_1_record_p50_ms, 3, "ms")}</td>
                    <td className="mono">{num(m.client_train_memory_overhead_mb_mean, 1, "MB")}</td>
                    <td className="mono">{pct(m.attack_f1)}</td>
                    <td>{m.fits_512mb_edge_budget ? "Yes" : "No"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted-text" style={{ marginTop: 8 }}>
            The federated LightGBM model is the smallest file and the fastest per record. A single decision tree needs
            a little less memory to load. Without DP the federated LightGBM has the best Attack F1 here; the DP noise
            (ε = 10) costs accuracy on this small dataset. During training it uses more memory than XGBoost or a
            decision tree, because it builds histograms in every round.
          </p>
        </section>
      )}

      <section className="card" aria-label="Real-time data">
        <h2 className="section-title">Does the data come in continuously?</h2>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.65, maxWidth: 1050 }}>
          In a real hospital, traffic never stops, so the detector has to check records as they arrive. Training is done
          once, offline, on the saved datasets. Detection is the real-time part. The <b>Live Traffic Monitor</b> page
          plays the WUSTL-EHMS-2020 recording through the trained model a few records at a time, like a gateway would
          see them. With “Keep streaming” turned on it starts the recording again at the end and keeps going until you
          press Stop. The <b>Test a Record</b> page is for checking one record (or a small batch) by hand.
        </p>
        <div className="btn-row" style={{ marginTop: 10 }}>
          <button type="button" className="btn btn-primary" onClick={() => navigate("/replay")}>
            Open Live Traffic Monitor
          </button>
        </div>
      </section>

      <section className="card" aria-label="Short forms">
        <h2 className="section-title">Short forms used on this website</h2>
        <div className="glossary-grid">
          {GLOSSARY.map((g) => (
            <div key={g.short} className="glossary-item">
              <b>{g.short}</b> = {g.full}. <span className="muted-text">{g.meaning}</span>
            </div>
          ))}
        </div>
      </section>
    </>
  );
}
