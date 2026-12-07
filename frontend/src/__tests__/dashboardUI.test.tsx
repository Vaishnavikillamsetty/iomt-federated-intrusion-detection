import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import {
  apiClient,
  DEFAULT_API_BASE_URL,
  parseFeaturePayload,
  resolveSafeApiBaseUrl,
  validateReplayStartInput,
} from "../api/client";
import { App } from "../App";
import { ConfusionMatrixHeatmap } from "../components/charts/ConfusionMatrixHeatmap";
import { DonutChart } from "../components/charts/DonutChart";
import { LineChart } from "../components/charts/LineChart";
import { PredictPage } from "../pages/PredictPage";
import { ReplayPage } from "../pages/ReplayPage";
import { SystemPage } from "../pages/SystemPage";

describe("API Client Validation", () => {
  it("rejects mismatched source_dataset and input_mode", () => {
    const err = validateReplayStartInput({
      model_id: "federated_iid",
      source_dataset: "wustl_raw",
      input_mode: "prescaled_processed",
      batch_size: 25,
      interval_ms: 200,
    });
    expect(err).toContain("requires input_mode 'raw_wustl'");
  });

  it("rejects NaN/Infinity strings and oversized batches > 500", () => {
    const nanRes = parseFeaturePayload('{"Temp": "NaN"}', false);
    expect(nanRes.error).toContain("cannot be NaN or Infinity");

    const bigBatch = Array.from({ length: 501 }, () => ({ Temp: 1.0 }));
    const batchRes = parseFeaturePayload(JSON.stringify(bigBatch), true);
    expect(batchRes.error).toContain("exceeds maximum of 500");
  });

  it("enforces safe HTTP(S) schemes in resolveSafeApiBaseUrl and clamps replay query limits", async () => {
    expect(resolveSafeApiBaseUrl("javascript:alert(1)")).toBe(DEFAULT_API_BASE_URL);
    expect(resolveSafeApiBaseUrl("ftp://example.com")).toBe(DEFAULT_API_BASE_URL);
    expect(resolveSafeApiBaseUrl("https://soc.hospital.local/")).toBe("https://soc.hospital.local");

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue({
      ok: true,
      status: 200,
      text: async () => JSON.stringify({ success: true, total_buffered: 0, returned_count: 0, max_buffer_size: 200, alerts: [] }),
    } as Response);
    await apiClient.getReplayAlerts(9999);
    expect(fetchSpy).toHaveBeenCalledWith(`${DEFAULT_API_BASE_URL}/replay/alerts?limit=200`, expect.any(Object));
  });
});

describe("Dashboard UI & Replay Lifecycle", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("renders Overview metrics from backend and handles missing values as N/A", async () => {
    vi.spyOn(apiClient, "getHealth").mockResolvedValue({
      success: true,
      status: "healthy",
      models_loaded: true,
      loaded_models: ["centralized_baseline", "federated_iid", "federated_non_iid"],
      model_load_error: null,
      uptime_seconds: 12.3,
    });
    vi.spyOn(apiClient, "getModels").mockResolvedValue({
      success: true,
      models: [
        {
          model_id: "centralized_baseline",
          model_type: "Centralized LightGBM Classifier (Phase 3)",
          num_features: 31,
          artifact_paths: ["models/baseline/lightgbm_baseline.joblib"],
          decision_threshold: null,
          client_weights: null,
        },
      ],
      supported_input_modes: ["raw_wustl", "prescaled_processed"],
      feature_count: 31,
      feature_names: ["Flgs", "Sport"],
      max_batch_size: 500,
      excluded_experimental_note: "Phase 5 noisy models excluded.",
    });
    vi.spyOn(apiClient, "getMetricsOverview").mockResolvedValue({
      success: true,
      source_files: {},
      baseline_evaluation: {
        model_name: "baseline",
        test_samples: 3264,
        accuracy: 0.97150735,
        precision: 0.87,
        recall: 0.9,
        f1_score: 0.888,
        macro_f1: 0.936,
        roc_auc: 0.988,
        pr_auc: 0.957,
        false_positive_rate: 0.018,
        false_negative_rate: 0.095,
        latency_ms_per_sample: 0.005,
        confusion_matrix: { true_negative: 2801, false_positive: 54, false_negative: 39, true_positive: 370 },
        top_10_features: [],
      },
      federated_evaluation: {
        comparison: {
          Centralized_Baseline: {
            accuracy: 0.9715,
            precision: 0.87,
            recall: 0.9,
            f1_score: 0.888,
            macro_f1: 0.936,
            roc_auc: 0.988,
            fpr: 0.018,
            fnr: 0.095,
            training_time_sec: 4.3,
            communication_kb: 0,
          },
        },
      },
      comparative_experiments: {},
      privacy_feasibility_stage1b: {
        stage: "stage1b_feasibility",
        status: "completed_awaiting_review",
        experiment_scope: {
          partition_type: "iid",
          client_id: 0,
          nominal_epsilon: 50,
          delta: 1e-5,
          clipping_threshold: 2,
          seeds: [42],
          test_samples: 3264,
        },
        source_client_metrics_reference: { accuracy: 0.9455, attack_f1: 0.7835, roc_auc: 0.962 },
        statistical_summary: {
          accuracy: { n: 5, mean: 0.5029, sample_std_ddof1: 0.1, ci_95_lower: 0.37, ci_95_upper: 0.63, min: 0.38, max: 0.62 },
          attack_f1: { n: 5, mean: 0.1246, sample_std_ddof1: 0.05, ci_95_lower: 0.05, ci_95_upper: 0.19, min: 0.07, max: 0.22 },
          roc_auc: { n: 5, mean: 0.3328, sample_std_ddof1: 0.1, ci_95_lower: 0.19, ci_95_upper: 0.46, min: 0.27, max: 0.52 },
        },
        scientific_disclaimer: "No formal end-to-end DP guarantee is claimed.",
      },
      privacy_option_c_summary: {
        phase: "phase5_option_c_bounded_completion",
        status: "completed",
        authorized_tiers: ["tier1_untouched", "tier2_clipped_zero_noise"],
        tier3_sweep_executed: false,
        discontinuation_rationale: "Tier 3 sweeps discontinued due to severe utility loss.",
        scientific_disclaimer: "Tier 1 and Tier 2 provide no DP guarantee.",
      },
      scientific_disclaimers: [],
    });

    render(<App />);
    await waitFor(() => expect(screen.getAllByText(/97\.15%/).length).toBeGreaterThanOrEqual(1));
    expect(screen.getByText("N/A (single centralized model)")).toBeTruthy();
    expect(screen.getByText(/No formal end-to-end DP guarantee is claimed/i)).toBeTruthy();
    expect(screen.getAllByText(/Top 10 Features — Baseline Only/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/No multi-round convergence curve is displayed/i)).toBeTruthy();
  });

  it("resumes polling on initial load when replay is running, escapes XSS payloads, and separates counters", async () => {
    const runningState = {
      success: true,
      status: "running" as const,
      is_running: true,
      termination_pending: false,
      status_detail: null,
      model_id: "federated_iid",
      source_dataset: "wustl_processed_test",
      input_mode: "prescaled_processed",
      batch_size: 10,
      interval_ms: 100,
      max_records: 20,
      processed_count: 10,
      normal_count: 9,
      attack_alert_count: 1,
      error_count: 1,
      last_error: '<script>alert("xss")</script>',
      started_at: "2026-12-02T10:00:00Z",
      stopped_at: null,
      timestamp_source: "replay_application_clock",
      simulation_note: "Simulated replay of recorded WUSTL-EHMS-2020 dataset traffic.",
      evaluation_summary: null,
    };
    const completedState = {
      ...runningState,
      status: "completed" as const,
      is_running: false,
      processed_count: 20,
      normal_count: 18,
      attack_alert_count: 2,
      evaluation_summary: {
        evaluated_records: 20,
        true_positive: 2,
        false_positive: 0,
        true_negative: 18,
        false_negative: 0,
      },
    };

    const statusSpy = vi
      .spyOn(apiClient, "getReplayStatus")
      .mockResolvedValueOnce(runningState)
      .mockResolvedValue(completedState);
    vi.spyOn(apiClient, "getReplayEvents").mockResolvedValue({
      success: true,
      total_buffered: 1,
      returned_count: 1,
      max_buffer_size: 500,
      timestamp_source: "replay_application_clock",
      timestamp_scope: "batch",
      inference_latency_scope: "batch_amortized_per_sample",
      events: [
        {
          event_id: "11111111-1111-4111-8111-111111111111",
          batch_id: "22222222-2222-4222-8222-222222222222",
          record_index: 0,
          timestamp: "2026-12-02T10:00:01Z",
          timestamp_source: "replay_application_clock",
          timestamp_scope: "batch",
          model_id: "federated_iid",
          prediction: "Attack",
          predicted_label: 1,
          attack_probability: 0.91,
          inference_latency_ms: 1.5,
          inference_latency_scope: "batch_amortized_per_sample",
        },
      ],
    });
    vi.spyOn(apiClient, "getReplayAlerts").mockResolvedValue({
      success: true,
      total_buffered: 1,
      returned_count: 1,
      max_buffer_size: 200,
      timestamp_source: "replay_application_clock",
      timestamp_scope: "batch",
      inference_latency_scope: "batch_amortized_per_sample",
      alerts: [
        {
          alert_id: "33333333-3333-4333-8333-333333333333",
          event_id: "11111111-1111-4111-8111-111111111111",
          batch_id: "22222222-2222-4222-8222-222222222222",
          record_index: 0,
          timestamp: "2026-12-02T10:00:01Z",
          timestamp_source: "replay_application_clock",
          timestamp_scope: "batch",
          model_id: "federated_iid",
          prediction: "Attack",
          attack_probability: 0.91,
          severity: "high",
          inference_latency_ms: 1.5,
          inference_latency_scope: "batch_amortized_per_sample",
        },
      ],
    });

    const { container } = render(<ReplayPage />);
    await waitFor(() => expect(screen.getByText("Status: running")).toBeTruthy());
    // XSS string rendered safely as text, never injected as a <script> element
    expect(container.querySelector("script")).toBeNull();
    expect(screen.getByText(/<script>alert\("xss"\)<\/script>/)).toBeTruthy();

    await waitFor(() => expect(screen.getByText("Status: completed")).toBeTruthy(), { timeout: 2500 });
    expect(statusSpy).toHaveBeenCalled();
    expect(screen.getByText("2 / 0")).toBeTruthy();
  });

  it("renders host-machine monitoring disclaimer and handles API errors cleanly", async () => {
    vi.spyOn(apiClient, "getHealth").mockResolvedValue({
      success: true,
      status: "healthy",
      models_loaded: true,
      loaded_models: ["centralized_baseline", "federated_iid", "federated_non_iid"],
      model_load_error: null,
      uptime_seconds: 55.2,
    });
    vi.spyOn(apiClient, "getSystemMonitoring").mockRejectedValueOnce(new Error("down"));
    render(<SystemPage />);
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());

    vi.spyOn(apiClient, "getSystemMonitoring").mockResolvedValueOnce({
      success: true,
      measurement_scope: "host_application_machine_only_not_iomt_medical_device",
      note: "Measures host machine only, NOT physical IoMT sensors.",
      cpu_usage_percent: 12.5,
      ram_usage_percent: 84.0,
      ram_used_bytes: 1000,
      ram_used_mb: 12000,
      ram_available_bytes: 500,
      ram_available_mb: 4000,
      ram_total_mb: 16000,
      backend_uptime_seconds: 55.2,
    });
    fireEvent.click(screen.getByRole("button", { name: /Refresh Host Telemetry/i }));
    await waitFor(() => expect(screen.getByText("12.5%")).toBeTruthy());
    expect(screen.getByText(/Measures host machine only/i)).toBeTruthy();
  });

  it("validates invalid JSON in PredictPage and renders valid single prediction", async () => {
    render(<PredictPage />);
    const textarea = screen.getByLabelText(/JSON Object of 31 WUSTL Features/i);
    fireEvent.change(textarea, { target: { value: "{bad json" } });
    fireEvent.click(screen.getByRole("button", { name: /Submit Prediction/i }));
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());

    vi.spyOn(apiClient, "predictSingle").mockResolvedValueOnce({
      success: true,
      model_id: "federated_iid",
      input_mode: "prescaled_processed",
      prediction: "Attack",
      predicted_label: 1,
      is_intrusion: true,
      attack_probability: 0.875,
      inference_latency_ms: 2.5,
      client_probabilities: { "0": 0.9, "1": 0.85, "2": 0.875 },
    });
    fireEvent.change(textarea, { target: { value: '{"Temp": 0.5}' } });
    fireEvent.click(screen.getByRole("button", { name: /Submit Prediction/i }));
    await waitFor(() => expect(screen.getByText("0.875000")).toBeTruthy());
    expect(screen.getByText(/Attack \(label=1\)/)).toBeTruthy();
    expect(
      screen.getAllByText("Predicted Class Probability Distribution").length
    ).toBeGreaterThanOrEqual(1);
  });

  it("renders batch class distribution donut on batch prediction", async () => {
    render(<PredictPage />);
    fireEvent.change(screen.getByLabelText("Request Mode"), { target: { value: "batch" } });
    const textarea = screen.getByLabelText(/JSON Array of Feature Objects/i);
    vi.spyOn(apiClient, "predictBatch").mockResolvedValueOnce({
      success: true,
      model_id: "centralized_baseline",
      input_mode: "prescaled_processed",
      total_records: 2,
      inference_latency_ms: 4.2,
      latency_ms_per_sample: 2.1,
      predictions: [
        { prediction: "Normal", predicted_label: 0, is_intrusion: false, attack_probability: 0.1 },
        { prediction: "Attack", predicted_label: 1, is_intrusion: true, attack_probability: 0.9 },
      ],
    });
    fireEvent.change(textarea, { target: { value: '[{"Temp": 0.1}, {"Temp": 0.9}]' } });
    fireEvent.click(screen.getByRole("button", { name: /Submit Prediction/i }));
    await waitFor(() =>
      expect(
        screen.getAllByText("Batch Prediction Class Distribution").length
      ).toBeGreaterThanOrEqual(1)
    );
  });

  it("handles empty, unavailable, and populated chart states honestly", () => {
    render(
      <>
        <DonutChart
          title="Empty Donut"
          subtitle="No data"
          slices={[]}
        />
        <DonutChart
          title="Unavailable Donut"
          subtitle="Missing backend field"
          slices={[]}
          unavailableReason="3-class breakdown unavailable."
        />
        <ConfusionMatrixHeatmap title="Missing CM" subtitle="None" matrix={null} />
        <LineChart
          title="Empty Line"
          subtitle="No points"
          points={[]}
          color="#22d3ee"
          emptyMessage="Waiting for samples..."
        />
      </>
    );
    expect(screen.getByText("No data available yet.")).toBeTruthy();
    expect(screen.getByText("3-class breakdown unavailable.")).toBeTruthy();
    expect(screen.getByText("N/A")).toBeTruthy();
    expect(screen.getByText("Waiting for samples...")).toBeTruthy();
  });
});
