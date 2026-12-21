import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  apiClient,
  ApiError,
  DEFAULT_API_BASE_URL,
  parseFeaturePayload,
  resolveSafeApiBaseUrl,
  validateReplayStartInput,
} from "../api/client";
import type { FederatedLightGBMResponse, UserRole } from "../api/types";
import { App } from "../App";
import { ConfusionMatrixHeatmap } from "../components/charts/ConfusionMatrixHeatmap";
import { DonutChart } from "../components/charts/DonutChart";
import { LineChart } from "../components/charts/LineChart";
import { AuthProvider } from "../context/AuthContext";
import { RouterProvider } from "../context/RouterContext";
import { PredictPage } from "../pages/PredictPage";
import { ReplayPage } from "../pages/ReplayPage";
import { SystemPage } from "../pages/SystemPage";

const SESSION_TOKEN_KEY = "iomt_soc_access_token";

function mockHealthyStartup() {
  vi.spyOn(apiClient, "getHealth").mockResolvedValue({
    success: true,
    status: "healthy",
    models_loaded: true,
    loaded_models: ["centralized_baseline", "federated_iid", "federated_non_iid"],
    model_load_error: null,
    uptime_seconds: 12.3,
  });
}

function mockAuthenticatedSession(role: UserRole = "admin") {
  window.sessionStorage.setItem(SESSION_TOKEN_KEY, `jwt-${role}-token`);
  vi.spyOn(apiClient, "getAuthMe").mockResolvedValue({
    success: true,
    user: {
      email: `${role}@iomt.local`,
      role,
      name: `Test ${role.toUpperCase()}`,
    },
  });
}

const FEDERATED_FIXTURE: FederatedLightGBMResponse = {
  success: true,
  source_files: ["results/metrics/fedlgbm/summary.json"],
  experiments: {
    headline_epsilon: "10",
    abstract_attack_vectors_at_headline_epsilon: {
      DDoS: {
        wustl_ehms: "not present in this dataset",
        ecu_ioht: { test_records: 100, detection_rate: 0.997, labels: ["Smurf Attack"] },
        ciciomt2024: { test_records: 200, detection_rate: 0.9995, labels: ["TCP_IP-DDoS-SYN"] },
      },
      "Data Injection": {
        wustl_ehms: { test_records: 184, detection_rate: 0.9565, labels: ["Data Alteration"] },
        ecu_ioht: "not present in this dataset",
        ciciomt2024: { test_records: 50, detection_rate: 0.5913, labels: ["MQTT-Malformed_Data"] },
      },
      "Man-in-the-Middle (MitM)": {
        wustl_ehms: { test_records: 225, detection_rate: 0.0444, labels: ["Spoofing"] },
        ecu_ioht: { test_records: 572, detection_rate: 1.0, labels: ["ARP Spoofing"] },
        ciciomt2024: { test_records: 1744, detection_rate: 0.7511, labels: ["ARP_Spoofing"] },
      },
    },
    runs: [
      {
        key: "wustl_ehms__binary__iid__eps10__seed42",
        dataset: "wustl_ehms",
        task: "binary",
        partition: "iid",
        epsilon: "10",
        seed: 42,
        achieved_epsilon: 10,
        secure_aggregation: "Flower SecAgg+",
        accuracy: 0.9283,
        f1: 0.6139,
        macro_f1: 0.78,
        roc_auc: 0.854,
        per_class_f1: {},
        model_file_kb: 44.2,
        wall_time_sec: 55.1,
      },
      {
        key: "wustl_ehms__binary__iid__epsinf__seed42",
        dataset: "wustl_ehms",
        task: "binary",
        partition: "iid",
        epsilon: "inf",
        seed: 42,
        achieved_epsilon: "inf",
        secure_aggregation: "Flower SecAgg+",
        accuracy: 0.9654,
        f1: 0.8454,
        macro_f1: 0.91,
        roc_auc: 0.9841,
        per_class_f1: {},
        model_file_kb: 129.5,
        wall_time_sec: 60.2,
      },
    ],
  },
  edge_efficiency: {
    methods: {
      "FedLGBM (SecAgg+ + DP eps=10)": {
        global_model_size_kb: 44.4,
        model_load_ram_mb: 1.5,
        latency_1_record_p50_ms: 0.019,
        client_train_memory_overhead_mb_mean: 31.6,
        attack_f1: 0.672,
        fits_512mb_edge_budget: true,
      },
    },
  },
};

function mockOverviewApis() {
  mockHealthyStartup();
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
      confusion_matrix: {
        true_negative: 2801,
        false_positive: 54,
        false_negative: 39,
        true_positive: 370,
      },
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
        Federated_IID: {
          accuracy: 0.968,
          precision: 0.85,
          recall: 0.89,
          f1_score: 0.87,
          macro_f1: 0.92,
          roc_auc: 0.981,
          fpr: 0.021,
          fnr: 0.11,
          training_time_sec: 5.1,
          communication_kb: 120,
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
        accuracy: {
          n: 5,
          mean: 0.5029,
          sample_std_ddof1: 0.1,
          ci_95_lower: 0.37,
          ci_95_upper: 0.63,
          min: 0.38,
          max: 0.62,
        },
        attack_f1: {
          n: 5,
          mean: 0.1246,
          sample_std_ddof1: 0.05,
          ci_95_lower: 0.05,
          ci_95_upper: 0.19,
          min: 0.07,
          max: 0.22,
        },
        roc_auc: {
          n: 5,
          mean: 0.3328,
          sample_std_ddof1: 0.1,
          ci_95_lower: 0.19,
          ci_95_upper: 0.46,
          min: 0.27,
          max: 0.52,
        },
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
  vi.spyOn(apiClient, "getMetricsEfficiency").mockResolvedValue({
    success: true,
    source_file: "results/model_efficiency.json",
    benchmark_name: "WUSTL-EHMS-2020 Tree Model Efficiency & Accuracy Benchmark",
    dataset: "WUSTL-EHMS-2020",
    split_protocol: { num_features: 31 },
    measurement_methodology: { n_jobs: 1 },
    models: [
      {
        model: "LightGBM",
        num_seeds: 5,
        seeds: [42, 43, 44, 45, 46],
        metrics: {
          serialized_model_size_kb: { mean: 420.5, std: 12.1 },
          model_only_memory_mb: { mean: 5.43, std: 0.12 },
          model_load_rss_delta_mb: { mean: 3.53, std: 0.10 },
          inference_tracemalloc_peak_mb: { mean: 1.90, std: 0.02 },
          peak_rss_mb: { mean: 145.2, std: 2.3 },
          training_time_sec: { mean: 0.421, std: 0.03 },
          inference_single_p50_ms: { mean: 0.1812, std: 0.01 },
          inference_single_p95_ms: { mean: 0.2511, std: 0.02 },
          inference_batch500_p50_ms: { mean: 1.24, std: 0.05 },
          inference_batch500_p95_ms: { mean: 1.56, std: 0.08 },
          accuracy: { mean: 0.9715, std: 0.001 },
          attack_f1: { mean: 0.888, std: 0.004 },
          roc_auc: { mean: 0.988, std: 0.002 },
          pr_auc: { mean: 0.957, std: 0.003 },
        },
      },
      {
        model: "DecisionTree",
        num_seeds: 5,
        seeds: [42, 43, 44, 45, 46],
        metrics: {
          serialized_model_size_kb: { mean: 87.3, std: 1.1 },
          model_only_memory_mb: { mean: 0.42, std: 0.05 },
          model_load_rss_delta_mb: { mean: 0.21, std: 0.04 },
          inference_tracemalloc_peak_mb: { mean: 0.21, std: 0.01 },
          peak_rss_mb: { mean: 139.9, std: 1.0 },
          training_time_sec: { mean: 0.794, std: 0.02 },
          inference_single_p50_ms: { mean: 0.5062, std: 0.01 },
          inference_single_p95_ms: { mean: 0.8816, std: 0.03 },
          inference_batch500_p50_ms: { mean: 0.807, std: 0.02 },
          inference_batch500_p95_ms: { mean: 1.178, std: 0.04 },
          accuracy: { mean: 0.9476, std: 0.002 },
          attack_f1: { mean: 0.7967, std: 0.005 },
          roc_auc: { mean: 0.8925, std: 0.003 },
          pr_auc: { mean: 0.6578, std: 0.004 },
        },
      },
    ],
    honesty_observations: ["DecisionTree had smaller joblib artifact than LightGBM."],
  });
  vi.spyOn(apiClient, "getMetricsFederated").mockResolvedValue(FEDERATED_FIXTURE);
  vi.spyOn(apiClient, "getMetricsEdge").mockRejectedValue(new Error("edge profile not mocked"));
  vi.spyOn(apiClient, "getMetricsDatasets").mockResolvedValue({
    success: true,
    source_file: "results/metrics/datasets_overview.json",
    datasets: [
      {
        dataset_id: "wustl_ehms",
        display_name: "WUSTL-EHMS-2020",
        num_total_samples: 16318,
        num_features: 31,
        group_column: "Block_ID",
        split_protocol: { primary_split: "canonical_row_stratified_80_20", train_samples: 10443, test_samples: 3264 },
        source_file: "results/metrics/datasets/wustl_ehms.json",
      },
      {
        dataset_id: "ciciomt2024",
        display_name: "CICIoMT2024 (MQTT + WiFi)",
        num_total_samples: 8775013,
        num_features: 45,
        group_column: "capture_group",
        split_protocol: { primary_split: "official_capture_disjoint_train_test_csvs", train_samples: 616943, test_samples: 1614182 },
        source_file: "results/metrics/datasets/ciciomt2024.json",
      },
    ],
    reports: {
      wustl_ehms: {
        dataset_id: "wustl_ehms",
        display_name: "WUSTL-EHMS-2020",
        num_total_samples: 16318,
        num_features: 31,
        features: ["Flgs", "Sport"],
        categorical_features: ["Flgs"],
        group_column: "Block_ID",
        split_protocol: { primary_split: "canonical_row_stratified_80_20", train_samples: 10443, test_samples: 3264 },
        class_mapping: {
          binary: { "0": "Normal", "1": "Attack" },
          multiclass: { "0": "Normal", "1": "Spoofing", "2": "Data Alteration" },
          original_label_counts: {},
          unified_family_counts: {},
        },
        metadata: { attack_families_absent: ["DDoS_DoS", "Recon"] },
        binary: {
          comparison: {
            Centralized_Baseline: {
              accuracy: 0.9697,
              precision: 0.86,
              recall: 0.9,
              f1_score: 0.8817,
              macro_f1: 0.93,
              roc_auc: 0.9877,
              pr_auc: 0.9561,
              fpr: 0.02,
              fnr: 0.1,
              training_time_sec: 1.0,
              communication_kb: 0,
            },
          },
          partition_strategy: {},
        },
        multiclass: {
          comparison: {
            Centralized_Baseline: {
              accuracy: 0.9727,
              macro_precision: 0.92,
              macro_recall: 0.94,
              macro_f1: 0.9323,
              weighted_f1: 0.9734,
              roc_auc_ovr_macro: 0.988,
              latency_ms_per_sample: 0.01,
              class_names: ["Normal", "Spoofing", "Data Alteration"],
              per_class_metrics: {
                Spoofing: { precision: 0.88, recall: 0.9, f1_score: 0.89, support: 225 },
              },
              confusion_matrix: { labels: ["Normal", "Spoofing"], matrix: [[2800, 50], [20, 205]] },
            },
          },
          partition_strategy: {},
        },
      },
      ciciomt2024: {
        dataset_id: "ciciomt2024",
        display_name: "CICIoMT2024 (MQTT + WiFi)",
        num_total_samples: 8775013,
        num_features: 45,
        features: ["Header_Length"],
        categorical_features: [],
        group_column: "capture_group",
        split_protocol: { primary_split: "official_capture_disjoint_train_test_csvs", train_samples: 616943, test_samples: 1614182 },
        class_mapping: {
          binary: { "0": "Normal", "1": "Attack" },
          multiclass: { "0": "Benign", "1": "DDoS_DoS", "2": "Recon", "3": "MitM_Spoofing", "4": "Data_Alteration_Injection" },
          original_label_counts: {},
          unified_family_counts: {},
        },
        metadata: { bluetooth_present: false },
        binary: {
          comparison: {
            Centralized_Baseline: {
              accuracy: 0.9989,
              precision: 0.9996,
              recall: 0.9993,
              f1_score: 0.9994,
              macro_f1: 0.99,
              roc_auc: 1.0,
              pr_auc: 1.0,
              fpr: 0.001,
              fnr: 0.001,
              training_time_sec: 1.2,
              communication_kb: 0,
            },
          },
          partition_strategy: {},
        },
        multiclass: {
          comparison: {
            Centralized_Baseline: {
              accuracy: 0.997,
              macro_precision: 0.82,
              macro_recall: 0.92,
              macro_f1: 0.8486,
              weighted_f1: 0.9976,
              roc_auc_ovr_macro: 0.999,
              latency_ms_per_sample: 0.02,
              class_names: ["Benign", "DDoS_DoS", "Recon", "MitM_Spoofing", "Data_Alteration_Injection"],
              per_class_metrics: {
                DDoS_DoS: { precision: 0.9999, recall: 0.9997, f1_score: 0.9998, support: 1545408 },
              },
              confusion_matrix: { labels: ["Benign", "DDoS_DoS"], matrix: [[37000, 607], [400, 1545008]] },
            },
          },
          partition_strategy: {},
        },
        sample_records: {
          normal: { Header_Length: 20 },
          attack: { Header_Length: 60 },
        },
      },
    },
    honesty_notes: [],
  });
}

function mockIdleReplayApis() {
  vi.spyOn(apiClient, "getReplayStatus").mockResolvedValue({
    success: true,
    status: "stopped",
    is_running: false,
    termination_pending: false,
    status_detail: null,
    model_id: "federated_iid",
    source_dataset: "wustl_processed_test",
    input_mode: "prescaled_processed",
    batch_size: 25,
    interval_ms: 200,
    max_records: null,
    processed_count: 0,
    normal_count: 0,
    attack_alert_count: 0,
    error_count: 0,
    last_error: null,
    started_at: null,
    stopped_at: null,
    timestamp_source: "replay_application_clock",
    simulation_note: "Simulated replay of recorded WUSTL-EHMS-2020 dataset traffic.",
    evaluation_summary: null,
  });
  vi.spyOn(apiClient, "getReplayEvents").mockResolvedValue({
    success: true,
    total_buffered: 0,
    returned_count: 0,
    max_buffer_size: 500,
    timestamp_source: "replay_application_clock",
    timestamp_scope: "batch",
    inference_latency_scope: "batch_amortized_per_sample",
    events: [],
  });
  vi.spyOn(apiClient, "getReplayAlerts").mockResolvedValue({
    success: true,
    total_buffered: 0,
    returned_count: 0,
    max_buffer_size: 200,
    timestamp_source: "replay_application_clock",
    timestamp_scope: "batch",
    inference_latency_scope: "batch_amortized_per_sample",
    alerts: [],
  });
}

describe("API Client Validation", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    window.sessionStorage.clear();
  });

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
      text: async () =>
        JSON.stringify({
          success: true,
          total_buffered: 0,
          returned_count: 0,
          max_buffer_size: 200,
          alerts: [],
        }),
    } as Response);
    await apiClient.getReplayAlerts(9999);
    expect(fetchSpy).toHaveBeenCalledWith(
      `${DEFAULT_API_BASE_URL}/replay/alerts?limit=200`,
      expect.any(Object)
    );
  });
});

describe("Dashboard UI & Replay Lifecycle", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllEnvs();
    window.sessionStorage.clear();
  });

  it("renders the Project Overview: datasets, abstract attacks, main results and short forms", async () => {
    mockAuthenticatedSession("admin");
    mockOverviewApis();

    render(<App initialPath="/overview" />);
    await waitFor(() =>
      expect(screen.getByRole("heading", { name: /Detection of the attacks named in the abstract/i })).toBeTruthy()
    );
    await waitFor(() => expect(screen.getAllByText("95.7%").length).toBeGreaterThanOrEqual(1));
    expect(screen.getAllByText("Not in this dataset").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("4.4%")).toBeTruthy();
    expect(screen.getByRole("heading", { name: /Datasets used in this project/i })).toBeTruthy();
    // Dataset names appear in the top bar and on the cards.
    expect(screen.getAllByText(/WUSTL-EHMS-2020/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText(/CICIoMT2024/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("61.39%")).toBeTruthy();
    expect(screen.getAllByText(/IoMT Intrusion Detection System \(IDS\)/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole("heading", { name: /Short forms used on this website/i })).toBeTruthy();
    // No internal step names on screen.
    expect(screen.queryByText(/Phase [345]/)).toBeNull();
  });

  it("renders Detailed Results metrics from backend and handles missing values as N/A", async () => {
    mockAuthenticatedSession("admin");
    mockOverviewApis();

    render(<App initialPath="/results" />);
    await waitFor(() => expect(screen.getAllByText(/97\.15%/).length).toBeGreaterThanOrEqual(1));
    expect(screen.getAllByText("Centralized").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("N/A").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Top 10 most useful features/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText(/Phase [345]/)).toBeNull();
  });

  it("renders Efficiency Benchmark table, switches bar chart metric, and shows honesty notes", async () => {
    mockAuthenticatedSession("viewer");
    mockOverviewApis();

    render(<App initialPath="/results" />);
    await waitFor(() =>
      expect(screen.getByText(/Efficiency Benchmark \(WUSTL-EHMS-2020, 5 Seeds, Mean ± Std\)/i)).toBeTruthy()
    );
    expect(screen.getAllByText("LightGBM").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("DecisionTree").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/DecisionTree had smaller joblib artifact than LightGBM/i)).toBeTruthy();
    expect(screen.getByText(/Model-Only Mem \(MB\)/i)).toBeTruthy();
    expect(screen.getByText(/ΔRSS 3\.53 \+ TM 1\.90/i)).toBeTruthy();
    expect(
      screen.getByRole("heading", {
        name: /Efficiency Benchmark Bar Chart — Model-Only Memory \(Load ΔRSS \+ Infer Tracemalloc MB\)/i,
      })
    ).toBeTruthy();

    fireEvent.change(screen.getByLabelText(/Bar Chart Metric:/i), {
      target: { value: "peak_rss_mb" },
    });
    expect(
      screen.getByRole("heading", {
        name: /Efficiency Benchmark Bar Chart — Peak Process RSS RAM \(MB, incl\. runtime\)/i,
      })
    ).toBeTruthy();
  });

  it("resumes polling on initial load when replay is running, escapes XSS payloads, and separates counters", async () => {
    mockAuthenticatedSession("admin");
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

    const { container } = render(
      <RouterProvider initialPath="/replay">
        <AuthProvider>
          <ReplayPage />
        </AuthProvider>
      </RouterProvider>
    );
    await waitFor(() => expect(screen.getByText("Status: running")).toBeTruthy());
    expect(container.querySelector("script")).toBeNull();
    expect(screen.getByText(/<script>alert\("xss"\)<\/script>/)).toBeTruthy();

    await waitFor(() => expect(screen.getByText("Status: completed")).toBeTruthy(), {
      timeout: 2500,
    });
    expect(statusSpy).toHaveBeenCalled();
    expect(screen.getByText("2 / 0")).toBeTruthy();
  });

  it("renders host-machine monitoring disclaimer and handles API errors cleanly", async () => {
    mockHealthyStartup();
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

  it("validates invalid JSON, loads authentic samples, and renders single prediction + Raw JSON in PredictPage", async () => {
    render(<PredictPage />);
    const textarea = screen.getByLabelText(/JSON Object of 31 WUSTL Features/i) as HTMLTextAreaElement;
    fireEvent.change(textarea, { target: { value: "{bad json" } });
    fireEvent.click(screen.getByRole("button", { name: /Submit Prediction/i }));
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());

    // Sample Loader populates authentic 31-feature JSON
    fireEvent.click(screen.getByRole("button", { name: /Load Sample Attack Record/i }));
    const parsedSample = JSON.parse(textarea.value) as Record<string, unknown>;
    expect(Object.keys(parsedSample)).toHaveLength(31);
    expect(parsedSample).toHaveProperty("Flgs");
    expect(parsedSample).toHaveProperty("ST");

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
    fireEvent.click(screen.getByRole("button", { name: /Submit Prediction/i }));
    await waitFor(() => expect(screen.getByText("0.875000")).toBeTruthy());
    expect(screen.getByText(/Attack \(label=1\)/)).toBeTruthy();
    expect(screen.getByLabelText(/Raw JSON response/i).textContent).toContain('"attack_probability": 0.875');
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

  it("handles empty, unavailable, and keyboard-focusable chart states honestly", () => {
    const { container } = render(
      <>
        <DonutChart title="Empty Donut" subtitle="No data" slices={[]} />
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
        <DonutChart
          title="Interactive Donut"
          subtitle="Keyboard focusable"
          slices={[
            { label: "Normal", value: 90, color: "#22c55e" },
            { label: "Attack", value: 10, color: "#ef4444" },
          ]}
        />
        <LineChart
          title="Interactive Line"
          subtitle="Keyboard focusable"
          points={[
            { xLabel: "#1", yValue: 12 },
            { xLabel: "#2", yValue: 88 },
          ]}
          color="#22d3ee"
        />
      </>
    );
    expect(screen.getByText("No data available yet.")).toBeTruthy();
    expect(screen.getByText("3-class breakdown unavailable.")).toBeTruthy();
    expect(screen.getByText("N/A")).toBeTruthy();
    expect(screen.getByText("Waiting for samples...")).toBeTruthy();
    expect(container.querySelectorAll('[tabindex="0"]').length).toBeGreaterThanOrEqual(4);
  });
});

describe("Authentication, RBAC & Protected Routing", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    window.sessionStorage.clear();
  });

  it("redirects unauthenticated user from protected route to LoginPage without calling protected APIs", async () => {
    mockHealthyStartup();
    vi.spyOn(apiClient, "getAuthMode").mockResolvedValue({
      success: true,
      demo_auth_enabled: false,
      environment: "development",
    });
    const metricsSpy = vi.spyOn(apiClient, "getMetricsOverview");

    render(<App initialPath="/overview" />);
    await waitFor(() => expect(screen.getByRole("heading", { name: /^Sign in$/i })).toBeTruthy());
    expect(metricsSpy).not.toHaveBeenCalled();
  });

  it("authenticates via LoginPage form, attaches Bearer Authorization header, and navigates to Overview", async () => {
    mockHealthyStartup();
    vi.spyOn(apiClient, "getAuthMode").mockResolvedValue({
      success: true,
      demo_auth_enabled: false,
      environment: "development",
    });
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/auth/login")) {
        return {
          ok: true,
          status: 200,
          text: async () =>
            JSON.stringify({
              success: true,
              access_token: "live-jwt-abc",
              token_type: "bearer",
              user: { email: "admin@iomt.local", role: "admin", name: "SOC Admin" },
            }),
        } as Response;
      }
      if (url.endsWith("/models")) {
        return {
          ok: true,
          status: 200,
          text: async () =>
            JSON.stringify({
              success: true,
              models: [],
              supported_input_modes: ["raw_wustl", "prescaled_processed"],
              feature_count: 31,
              feature_names: ["Flgs"],
              max_batch_size: 500,
              excluded_experimental_note: "excluded",
            }),
        } as Response;
      }
      if (url.endsWith("/metrics/overview")) {
        return {
          ok: true,
          status: 200,
          text: async () =>
            JSON.stringify({
              success: true,
              source_files: {},
              baseline_evaluation: null,
              federated_evaluation: null,
              comparative_experiments: null,
              privacy_feasibility_stage1b: null,
              privacy_option_c_summary: null,
              scientific_disclaimers: [],
            }),
        } as Response;
      }
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ success: true }),
      } as Response;
    });

    render(<App initialPath="/login" />);
    await waitFor(() => expect(screen.getByLabelText(/Email Address/i)).toBeTruthy());

    fireEvent.change(screen.getByLabelText(/Email Address/i), {
      target: { value: "admin@iomt.local" },
    });
    fireEvent.change(screen.getByLabelText(/^Password$/i), {
      target: { value: "TestPass123!" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^Sign In$/i }));

    await waitFor(() => expect(screen.getByText("SOC Admin")).toBeTruthy());
    expect(window.sessionStorage.getItem(SESSION_TOKEN_KEY)).toBe("live-jwt-abc");

    const protectedCall = fetchSpy.mock.calls.find(([url]) => String(url).endsWith("/metrics/federated"));
    expect(protectedCall).toBeTruthy();
    const requestInit = protectedCall?.[1] as RequestInit | undefined;
    const headers = new Headers(requestInit?.headers);
    expect(headers.get("Authorization")).toBe("Bearer live-jwt-abc");
  });

  it("displays readable ErrorBanner on invalid login credentials", async () => {
    mockHealthyStartup();
    vi.spyOn(apiClient, "getAuthMode").mockResolvedValue({
      success: true,
      demo_auth_enabled: false,
      environment: "development",
    });
    vi.spyOn(apiClient, "login").mockRejectedValueOnce(
      new ApiError(401, "INVALID_CREDENTIALS", "Invalid email or password.")
    );

    render(<App initialPath="/login" />);
    fireEvent.change(screen.getByLabelText(/Email Address/i), {
      target: { value: "admin@iomt.local" },
    });
    fireEvent.change(screen.getByLabelText(/^Password$/i), {
      target: { value: "wrongpass" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^Sign In$/i }));

    await waitFor(() => expect(screen.getByText(/Invalid email or password\./i)).toBeTruthy());
    expect(window.sessionStorage.getItem(SESSION_TOKEN_KEY)).toBeNull();
  });

  it("renders demo quick-fill buttons only when demo auth is enabled on backend & env, and authenticates on click", async () => {
    mockHealthyStartup();
    vi.stubEnv("VITE_DEMO_AUTH_ENABLED", "true");
    vi.stubEnv("VITE_DEMO_ADMIN_EMAIL", "admin@iomt.local");
    vi.stubEnv("VITE_DEMO_ADMIN_PASSWORD", "env-demo-secret");

    vi.spyOn(apiClient, "getAuthMode").mockResolvedValueOnce({
      success: true,
      demo_auth_enabled: true,
      environment: "development",
    });
    const loginSpy = vi.spyOn(apiClient, "login").mockResolvedValueOnce({
      success: true,
      access_token: "demo-jwt-admin",
      token_type: "bearer",
      expires_in: 3600,
      user: { email: "admin@iomt.local", role: "admin", name: "SOC Admin" },
    });
    mockOverviewApis();

    const { unmount } = render(<App initialPath="/login" />);
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /Demo as Admin/i })).toBeTruthy()
    );
    fireEvent.click(screen.getByRole("button", { name: /Demo as Admin/i }));
    await waitFor(() =>
      expect(loginSpy).toHaveBeenCalledWith({
        email: "admin@iomt.local",
        password: "env-demo-secret",
      })
    );
    await waitFor(() => expect(screen.getByText("SOC Admin")).toBeTruthy());
    unmount();

    // Now verify demo buttons disappear when backend reports demo_auth_enabled=false
    window.sessionStorage.clear();
    vi.spyOn(apiClient, "getAuthMode").mockResolvedValueOnce({
      success: true,
      demo_auth_enabled: false,
      environment: "production",
    });
    render(<App initialPath="/login" />);
    await waitFor(() =>
      expect(screen.getByText(/Demo credentials are disabled in this environment/i)).toBeTruthy()
    );
    expect(screen.queryByRole("button", { name: /Demo as Admin/i })).toBeNull();
  });

  it("clears sessionStorage and redirects to Login on explicit Logout", async () => {
    mockAuthenticatedSession("admin");
    mockOverviewApis();
    vi.spyOn(apiClient, "getAuthMode").mockResolvedValue({
      success: true,
      demo_auth_enabled: false,
      environment: "development",
    });

    render(<App initialPath="/overview" />);
    await waitFor(() => expect(screen.getByRole("button", { name: /Logout/i })).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /Logout/i }));
    await waitFor(() => expect(screen.getByRole("heading", { name: /^Sign in$/i })).toBeTruthy());
    expect(window.sessionStorage.getItem(SESSION_TOKEN_KEY)).toBeNull();
  });

  it("logs out on HTTP 401 session expiry, whereas Analyst on /system receives 403 Access Denied without logout", async () => {
    window.sessionStorage.setItem(SESSION_TOKEN_KEY, "expiring-jwt-token");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/auth/me")) {
        return {
          ok: true,
          status: 200,
          text: async () =>
            JSON.stringify({
              success: true,
              user: { email: "admin@iomt.local", role: "admin", name: "SOC Admin" },
            }),
        } as Response;
      }
      if (url.endsWith("/health")) {
        return {
          ok: true,
          status: 200,
          text: async () =>
            JSON.stringify({
              success: true,
              status: "healthy",
              models_loaded: true,
              loaded_models: ["federated_iid"],
              model_load_error: null,
              uptime_seconds: 10,
            }),
        } as Response;
      }
      if (url.endsWith("/auth/mode")) {
        return {
          ok: true,
          status: 200,
          text: async () =>
            JSON.stringify({ success: true, demo_auth_enabled: false, environment: "development" }),
        } as Response;
      }
      return {
        ok: false,
        status: 401,
        text: async () =>
          JSON.stringify({ error: "UNAUTHORIZED", detail: "Signature has expired." }),
      } as Response;
    });

    const { unmount } = render(<App initialPath="/overview" />);
    await waitFor(() =>
      expect(screen.getByText(/Session expired or invalid token\. Please sign in again\./i)).toBeTruthy()
    );
    expect(window.sessionStorage.getItem(SESSION_TOKEN_KEY)).toBeNull();
    unmount();

    // Analyst visiting /system stays authenticated and sees 403 Access Denied
    vi.restoreAllMocks();
    mockAuthenticatedSession("analyst");
    mockHealthyStartup();
    const sysSpy = vi.spyOn(apiClient, "getSystemMonitoring");
    render(<App initialPath="/system" />);
    await waitFor(() => expect(screen.getAllByText(/403 — Access Denied/i).length).toBeGreaterThanOrEqual(1));
    expect(sysSpy).not.toHaveBeenCalled();
    expect(window.sessionStorage.getItem(SESSION_TOKEN_KEY)).toBe("jwt-analyst-token");
  });

  it("enforces role-specific navigation visibility, disabled Analyst replay controls, and read-only Viewer mode", async () => {
    // 1. Analyst role: sees Overview, Replay, Prediction Lab; hides System Monitoring; /replay has disabled controls with tooltip
    mockAuthenticatedSession("analyst");
    mockHealthyStartup();
    mockIdleReplayApis();

    const analystRender = render(<App initialPath="/replay" />);
    await waitFor(() => expect(screen.getByText("Status: stopped")).toBeTruthy());
    expect(screen.getByRole("button", { name: /^Project Overview$/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /^Test a Record$/i })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^System Health$/i })).toBeNull();

    const startBtn = screen.getByRole("button", { name: /Start Replay/i }) as HTMLButtonElement;
    expect(startBtn.disabled).toBe(true);
    expect(startBtn.title).toBe("Requires Admin role");
    expect(screen.getAllByText("Requires Admin role").length).toBeGreaterThanOrEqual(1);
    analystRender.unmount();

    // 2. Viewer role: hides Prediction Lab & System Monitoring; hides Start/Stop; blocks /predict with 403
    window.sessionStorage.clear();
    mockAuthenticatedSession("viewer");
    mockHealthyStartup();
    mockIdleReplayApis();

    const viewerReplay = render(<App initialPath="/replay" />);
    await waitFor(() => expect(screen.getByText("Read-Only Auditor Mode")).toBeTruthy());
    expect(screen.queryByRole("button", { name: /^Test a Record$/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /^System Health$/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /Start Replay/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /Stop Replay/i })).toBeNull();
    viewerReplay.unmount();

    window.sessionStorage.clear();
    mockAuthenticatedSession("viewer");
    mockHealthyStartup();
    render(<App initialPath="/predict" />);
    await waitFor(() => expect(screen.getAllByText(/403 — Access Denied/i).length).toBeGreaterThanOrEqual(1));
  });

  it("supports sortable Detailed Results tables and responsive mobile navigation drawer", async () => {
    mockAuthenticatedSession("admin");
    mockOverviewApis();

    const { container } = render(<App initialPath="/results" />);
    await waitFor(() =>
      expect(screen.getAllByRole("button", { name: /^Accuracy$/i }).length).toBeGreaterThanOrEqual(1)
    );

    const accuracySortBtn = screen.getAllByRole("button", { name: /^Accuracy$/i })[0];
    const getRowOrder = () =>
      Array.from(container.querySelectorAll("tbody tr")).map((tr) => tr.textContent ?? "");
    fireEvent.click(accuracySortBtn);
    const afterDescSort = getRowOrder();
    fireEvent.click(accuracySortBtn);
    const afterAscSort = getRowOrder();
    expect(afterAscSort[0]).not.toBe(afterDescSort[0]);

    const openMenuBtn = screen.getByRole("button", { name: /Open navigation menu/i });
    fireEvent.click(openMenuBtn);
    expect(openMenuBtn.getAttribute("aria-expanded")).toBe("true");

    fireEvent.keyDown(window, { key: "Escape" });
    expect(openMenuBtn.getAttribute("aria-expanded")).toBe("false");
  });

  it("switches multi-dataset comparison in Detailed Results and prefixed multiclass prediction in PredictPage", async () => {
    mockAuthenticatedSession("admin");
    mockOverviewApis();

    const overviewView = render(<App initialPath="/results" />);
    await waitFor(() =>
      expect(
        screen.getByRole("heading", { name: /Cross-Domain Multi-Dataset Validation/i })
      ).toBeTruthy()
    );
    expect(screen.getByText(/Attack families absent in WUSTL-EHMS-2020/i)).toBeTruthy();

    fireEvent.change(screen.getByLabelText(/^Dataset:$/i), { target: { value: "ciciomt2024" } });
    expect(screen.getByText(/Bluetooth traffic is absent on disk/i)).toBeTruthy();
    expect(screen.getByText(/84\.86%/i)).toBeTruthy();
    overviewView.unmount();

    window.sessionStorage.clear();
    mockAuthenticatedSession("analyst");
    mockOverviewApis();
    const predictSpy = vi.spyOn(apiClient, "predictSingle").mockResolvedValue({
      success: true,
      model_id: "ciciomt2024__multiclass__federated_iid",
      input_mode: "raw_dataset",
      dataset_id: "ciciomt2024",
      task_type: "multiclass",
      prediction: "DDoS_DoS",
      predicted_label: 1,
      is_intrusion: true,
      attack_probability: 0.991,
      inference_latency_ms: 1.2,
      class_probabilities: { Benign: 0.009, DDoS_DoS: 0.991 },
    });

    render(<App initialPath="/predict" />);
    await waitFor(() => expect(screen.getByLabelText(/^Target Dataset$/i)).toBeTruthy());
    fireEvent.change(screen.getByLabelText(/^Target Dataset$/i), { target: { value: "ciciomt2024" } });
    fireEvent.change(screen.getByLabelText(/^Classification Task$/i), {
      target: { value: "multiclass" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Load Sample Attack Record/i }));
    fireEvent.click(screen.getByRole("button", { name: /Submit Prediction/i }));

    await waitFor(() => expect(screen.getByText(/DDoS_DoS \(label=1\)/i)).toBeTruthy());
    expect(predictSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        model_id: "ciciomt2024__multiclass__fedlgbm_secagg_dp",
        input_mode: "raw_dataset",
      })
    );
  });

  it("renders Privacy page epsilon-vs-utility curves and non-private baseline comparison", async () => {
    mockAuthenticatedSession("viewer");
    mockHealthyStartup();
    vi.spyOn(apiClient, "getMetricsPrivacy").mockResolvedValue({
      success: true,
      source_file: "results/metrics/privacy_sweep.json",
      benchmark_name: "FedDPHistogramStrategy + X25519 SecAgg + Opacus RDP Privacy-Utility Sweep",
      dataset: "WUSTL-EHMS-2020",
      privacy_mechanism: {
        secagg_protocol: "Pairwise X25519 + SHA-256 CTR over Z_{2^61-1}",
        accountant: "opacus.accountants.RDPAccountant",
      },
      partitions: {
        federated_iid: {
          label: "Federated IID (3 Clients)",
          non_private_soft_voting_baseline: {
            label: "Non-Private FedSoftVoting Baseline (Phase 4 IID, server_round=1)",
            epsilon: "inf (no DP, no SecAgg)",
            accuracy: 0.9568,
            attack_f1: 0.8208,
            roc_auc: 0.9746,
            communication_kb: 1527.58,
          },
          epsilon_sweep: [
            {
              epsilon_label: "1",
              target_epsilon: 1.0,
              achieved_epsilon: 0.999,
              delta: 1e-5,
              noise_multiplier: 13.59,
              sigma_total: 27.18,
              communication_kb: 360.0,
              num_seeds: 5,
              seeds: [42, 43, 44, 45, 46],
              max_lgb_export_diff: 0.0,
              metrics: {
                accuracy: { mean: 0.9216, std: 0.003 },
                attack_f1: { mean: 0.5923, std: 0.0138 },
                roc_auc: { mean: 0.7464, std: 0.033 },
              },
              utility_cost_vs_dp_inf: { accuracy_drop: 0.0169, attack_f1_drop: 0.089, roc_auc_drop: 0.1345 },
              utility_cost_vs_soft_voting_non_private: { accuracy_drop: 0.0352, attack_f1_drop: 0.2285, roc_auc_drop: 0.2282 },
            },
            {
              epsilon_label: "inf",
              target_epsilon: "inf",
              achieved_epsilon: "inf",
              delta: null,
              noise_multiplier: 0.0,
              sigma_total: 0.0,
              communication_kb: 360.0,
              num_seeds: 5,
              seeds: [42, 43, 44, 45, 46],
              max_lgb_export_diff: 0.0,
              metrics: {
                accuracy: { mean: 0.9385, std: 0.0005 },
                attack_f1: { mean: 0.6813, std: 0.0021 },
                roc_auc: { mean: 0.8809, std: 0.0022 },
              },
              utility_cost_vs_dp_inf: { accuracy_drop: 0, attack_f1_drop: 0, roc_auc_drop: 0 },
              utility_cost_vs_soft_voting_non_private: { accuracy_drop: 0.0183, attack_f1_drop: 0.1395, roc_auc_drop: 0.0937 },
            },
          ],
        },
      },
      deprecated_posthoc_comparison: {
        method: "Deprecated Stage 1b",
        accuracy_mean: 0.5029,
        attack_f1_mean: 0.1246,
        roc_auc_mean: 0.3328,
      },
      limitations_and_gaps_ref: "GAPS.md",
      honesty_notes: ["Non-private FedSoftVoting remains clearly labeled non-private baseline."],
    });

    vi.spyOn(apiClient, "getMetricsFederated").mockResolvedValue(FEDERATED_FIXTURE);

    render(<App initialPath="/privacy" />);
    await waitFor(() =>
      expect(screen.getByText(/Earlier SecAgg \+ Differential Privacy sweep/i)).toBeTruthy()
    );
    await waitFor(() =>
      expect(
        screen.getByRole("heading", { name: /Federated LightGBM with Flower, SecAgg\+ and Differential Privacy/i })
      ).toBeTruthy()
    );
    expect(screen.getAllByText("61.39%").length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText(/Stage 1b/i)).toBeNull();
    expect(
      screen.getByRole("heading", { name: /Privacy–Utility Curve: Attack F1 vs\. Epsilon/i })
    ).toBeTruthy();
    expect(
      screen.getAllByText(/Non-Private one-round voting Baseline/i).length
    ).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/59\.23% ± 1\.38%/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/82\.08% F1/i)).toBeTruthy();
  });

  it("streams full max_records progress and cumulative severity breakdown on ReplayPage", async () => {
    mockAuthenticatedSession("admin");
    mockHealthyStartup();
    vi.spyOn(apiClient, "getReplayStatus").mockResolvedValue({
      success: true,
      status: "completed",
      is_running: false,
      termination_pending: false,
      status_detail: null,
      model_id: "federated_iid",
      source_dataset: "wustl_processed_test",
      input_mode: "prescaled_processed",
      batch_size: 25,
      interval_ms: 200,
      max_records: 200,
      processed_count: 200,
      normal_count: 178,
      attack_alert_count: 22,
      severity_breakdown: { high: 17, medium: 5 },
      error_count: 0,
      last_error: null,
      started_at: "2026-03-22T00:00:00Z",
      stopped_at: "2026-03-22T00:00:02Z",
      timestamp_source: "replay_application_clock",
      simulation_note: "Simulated replay of recorded WUSTL-EHMS-2020 dataset traffic.",
      evaluation_summary: null,
    });
    vi.spyOn(apiClient, "getReplayEvents").mockResolvedValue({
      success: true,
      total_buffered: 200,
      returned_count: 1,
      max_buffer_size: 500,
      timestamp_source: "replay_application_clock",
      timestamp_scope: "batch",
      inference_latency_scope: "batch_amortized_per_sample",
      events: [
        {
          event_id: "evt-200",
          batch_id: "batch-8",
          record_index: 199,
          timestamp: "2026-03-22T00:00:02Z",
          timestamp_source: "replay_application_clock",
          timestamp_scope: "batch",
          model_id: "federated_iid",
          prediction: "Attack",
          predicted_label: 1,
          attack_probability: 0.94,
          inference_latency_ms: 0.4,
          inference_latency_scope: "batch_amortized_per_sample",
        },
      ],
    });
    vi.spyOn(apiClient, "getReplayAlerts").mockResolvedValue({
      success: true,
      total_buffered: 22,
      returned_count: 1,
      max_buffer_size: 200,
      timestamp_source: "replay_application_clock",
      timestamp_scope: "batch",
      inference_latency_scope: "batch_amortized_per_sample",
      alerts: [
        {
          alert_id: "al-22",
          event_id: "evt-200",
          batch_id: "batch-8",
          record_index: 199,
          timestamp: "2026-03-22T00:00:02Z",
          timestamp_source: "replay_application_clock",
          timestamp_scope: "batch",
          model_id: "federated_iid",
          prediction: "Attack",
          attack_probability: 0.94,
          severity: "high",
          inference_latency_ms: 0.4,
          inference_latency_scope: "batch_amortized_per_sample",
        },
      ],
    });

    render(<App initialPath="/replay" />);
    await waitFor(() => expect(screen.getByText(/Stream progress: 100%/i)).toBeTruthy());
    expect(screen.getByText(/High: 17 \| Medium: 5/i)).toBeTruthy();
  });
});
