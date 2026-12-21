export type DatasetId = "wustl_ehms" | "ecu_ioht" | "ciciomt2024";
export type TaskType = "binary" | "multiclass";
export type ModelId = string;
export type InputMode = "raw_wustl" | "raw_dataset" | "prescaled_processed";
export type SourceDataset = "wustl_processed_test" | "wustl_raw";
export type ReplayState = "stopped" | "running" | "stopping" | "completed" | "error";
export type UserRole = "admin" | "analyst" | "viewer";

export interface AuthenticatedUser {
  email: string;
  name: string;
  role: UserRole;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface LoginResponse {
  success: boolean;
  access_token: string;
  token_type: "bearer";
  expires_in: number;
  user: AuthenticatedUser;
}

export interface AuthMeResponse {
  success: boolean;
  user: AuthenticatedUser;
}

export interface AuthModeResponse {
  success: boolean;
  environment: "development" | "production";
  demo_auth_enabled: boolean;
}

export interface ErrorResponsePayload {
  success: false;
  error: string;
  detail: unknown;
}

export interface HealthResponse {
  success: boolean;
  status: string;
  models_loaded: boolean;
  loaded_models: string[];
  model_load_error: string | null;
  uptime_seconds: number;
}

export interface ModelMetadata {
  model_id: ModelId;
  model_type: string;
  dataset_id?: string;
  task_type?: TaskType | string;
  num_features: number;
  feature_names?: string[] | null;
  class_names?: string[] | null;
  artifact_paths: string[];
  decision_threshold?: number | null;
  client_weights?: Record<string, number> | null;
}

export interface ModelsListResponse {
  success: boolean;
  models: ModelMetadata[];
  supported_input_modes: InputMode[];
  feature_count: number;
  feature_names: string[];
  dataset_schemas?: Record<string, Record<string, unknown>>;
  max_batch_size: number;
  excluded_experimental_note: string;
}

export interface ComparisonEntry {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  macro_f1: number;
  roc_auc: number;
  pr_auc?: number;
  fpr: number;
  fnr: number;
  training_time_sec: number;
  communication_kb: number;
}

export interface ComparativeExperimentEntry {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  fpr: number;
  fnr: number;
  false_positives: number;
  false_negatives: number;
  training_time_sec: number;
  num_features: number;
}

export interface StatSummaryEntry {
  n: number;
  mean: number;
  sample_std_ddof1: number;
  ci_95_lower: number;
  ci_95_upper: number;
  min: number;
  max: number;
}

export interface MetricsOverviewResponse {
  success: boolean;
  source_files: Record<string, string>;
  baseline_evaluation: {
    model_name: string;
    test_samples: number;
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    macro_f1: number;
    roc_auc: number;
    pr_auc: number;
    false_positive_rate: number;
    false_negative_rate: number;
    latency_ms_per_sample: number;
    confusion_matrix: {
      true_negative: number;
      false_positive: number;
      false_negative: number;
      true_positive: number;
    };
    top_10_features: Array<{ feature: string; importance_gain: number }>;
    classification_report?: Record<
      string,
      { precision?: number; recall?: number; "f1-score"?: number; support?: number }
    >;
  };
  federated_evaluation: {
    comparison: Record<string, ComparisonEntry>;
    iid_full_results?: {
      confusion_matrix?: {
        true_negative: number;
        false_positive: number;
        false_negative: number;
        true_positive: number;
      };
      per_client_metrics?: Record<
        string,
        {
          client_id: number;
          accuracy: number;
          precision: number;
          recall: number;
          f1_score: number;
          roc_auc: number;
        }
      >;
    };
    non_iid_full_results?: {
      confusion_matrix?: {
        true_negative: number;
        false_positive: number;
        false_negative: number;
        true_positive: number;
      };
      per_client_metrics?: Record<
        string,
        {
          client_id: number;
          accuracy: number;
          precision: number;
          recall: number;
          f1_score: number;
          roc_auc: number;
        }
      >;
    };
  };
  comparative_experiments: Record<string, ComparativeExperimentEntry>;
  privacy_feasibility_stage1b: {
    stage: string;
    status: string;
    experiment_scope: {
      partition_type: string;
      client_id: number;
      nominal_epsilon: number;
      delta: number;
      clipping_threshold: number;
      seeds: number[];
      test_samples: number;
    };
    source_client_metrics_reference: Record<string, number>;
    statistical_summary: Record<string, StatSummaryEntry>;
    scientific_disclaimer: string;
  };
  privacy_option_c_summary: {
    phase: string;
    status: string;
    authorized_tiers: string[];
    tier3_sweep_executed: boolean;
    discontinuation_rationale: string;
    scientific_disclaimer: string;
  };
  scientific_disclaimers: string[];
}

export interface EfficiencyStatEntry {
  mean: number;
  std: number;
  values?: number[];
}

export interface EfficiencyModelEntry {
  model: string;
  num_seeds: number;
  seeds: number[];
  native_model_size_kb?: EfficiencyStatEntry | null;
  metrics: Record<string, EfficiencyStatEntry>;
}

export interface MetricsEfficiencyResponse {
  success: boolean;
  source_file: string;
  benchmark_name: string;
  dataset: string;
  split_protocol: Record<string, unknown>;
  measurement_methodology: Record<string, unknown>;
  models: EfficiencyModelEntry[];
  honesty_observations: string[];
}

export interface MultiClassMethodMetrics {
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_f1: number;
  roc_auc_ovr_macro: number | null;
  latency_ms_per_sample: number;
  training_time_sec?: number;
  communication_kb?: number;
  class_names: string[];
  per_class_metrics: Record<
    string,
    {
      precision: number;
      recall: number;
      f1_score: number;
      support: number;
    }
  >;
  confusion_matrix: {
    labels: string[];
    matrix: number[][];
  };
}

export interface DatasetEvaluationReport {
  dataset_id: string;
  display_name: string;
  num_total_samples: number;
  num_features: number;
  features: string[];
  categorical_features: string[];
  group_column: string | null;
  split_protocol: Record<string, unknown>;
  class_mapping: {
    binary: Record<string, string>;
    multiclass: Record<string, string>;
    original_label_counts: Record<string, number>;
    unified_family_counts: Record<string, number>;
  };
  metadata: Record<string, unknown>;
  binary: {
    comparison: Record<string, ComparisonEntry>;
    partition_strategy: Record<string, unknown>;
    session_group_ablation?: Record<string, unknown>;
  };
  multiclass: {
    comparison: Record<string, MultiClassMethodMetrics>;
    partition_strategy: Record<string, unknown>;
  };
  sample_records?: {
    normal?: Record<string, string | number>;
    attack?: Record<string, string | number>;
  };
}

export interface MultiDatasetMetricsResponse {
  success: boolean;
  source_file: string;
  datasets: Array<{
    dataset_id: string;
    display_name: string;
    num_total_samples: number;
    num_features: number;
    group_column: string | null;
    split_protocol: Record<string, unknown>;
    source_file: string;
  }>;
  reports: Record<string, DatasetEvaluationReport>;
  honesty_notes: string[];
}

export interface PrivacySweepEntry {
  epsilon_label: string;
  target_epsilon: number | string;
  achieved_epsilon: number | string;
  delta: number | null;
  noise_multiplier: number;
  sigma_total: number;
  communication_kb: number;
  num_seeds: number;
  seeds: number[];
  max_lgb_export_diff: number;
  metrics: Record<string, EfficiencyStatEntry>;
  utility_cost_vs_dp_inf: {
    accuracy_drop: number;
    attack_f1_drop: number;
    roc_auc_drop: number;
  };
  utility_cost_vs_soft_voting_non_private: {
    accuracy_drop: number;
    attack_f1_drop: number;
    roc_auc_drop: number;
  };
}

export interface PrivacyPartitionSweep {
  label: string;
  non_private_soft_voting_baseline: {
    label: string;
    epsilon: string;
    accuracy: number;
    attack_f1: number;
    roc_auc: number;
    pr_auc?: number | null;
    communication_kb: number;
  };
  epsilon_sweep: PrivacySweepEntry[];
}

export interface PrivacySweepResponse {
  success: boolean;
  source_file: string;
  benchmark_name: string;
  dataset: string;
  privacy_mechanism: Record<string, unknown>;
  partitions: Record<string, PrivacyPartitionSweep>;
  deprecated_posthoc_comparison?: {
    method: string;
    accuracy_mean: number | null;
    attack_f1_mean: number | null;
    roc_auc_mean: number | null;
    note?: string;
  } | null;
  limitations_and_gaps_ref: string;
  honesty_notes: string[];
}

export interface EdgeProfileModelEntry {
  model_id: string;
  display_name: string;
  privacy_tag: string;
  artifact_paths: string[];
  model_size_kb: number;
  load_time_ms: number;
  model_only_memory_mb: number;
  model_load_rss_delta_mb: number;
  inference_tracemalloc_peak_mb: number;
  peak_rss_mb: number;
  memory_budget_mb: number;
  within_512mb_budget: boolean;
  budget_headroom_mb: number;
  single_record_p50_ms: number;
  single_record_p95_ms: number;
  single_record_p99_ms: number;
  batch500_p50_ms: number;
  batch500_p95_ms: number;
  throughput_records_per_sec: number;
  cpu_affinity_applied: boolean;
  pinned_cpu_cores: number[];
}

export interface EdgeProfileResponse {
  success: boolean;
  source_file: string;
  benchmark_name: string;
  dataset: string;
  execution_environment: {
    profiling_method: string;
    host_os?: string;
    python_version?: string;
    docker_detected?: boolean;
    cgroup_memory_limit_mb?: number | null;
    cpu_constraint?: string;
    memory_budget_mb?: number;
    reproducible_docker_command?: string;
    honesty_note?: string;
  };
  models: EdgeProfileModelEntry[];
}

export interface SinglePredictionRequest {
  model_id: ModelId;
  input_mode: InputMode;
  features: Record<string, unknown>;
}

export interface SinglePredictionResponse {
  success: boolean;
  model_id: ModelId;
  input_mode: InputMode;
  dataset_id?: string;
  task_type?: TaskType | string;
  prediction: string;
  predicted_label: number;
  is_intrusion: boolean;
  attack_probability: number;
  inference_latency_ms: number;
  client_probabilities?: Record<string, number> | null;
  class_probabilities?: Record<string, number> | null;
}

export interface BatchPredictionRequest {
  model_id: ModelId;
  input_mode: InputMode;
  features: Array<Record<string, unknown>>;
}

export interface BatchPredictionResponse {
  success: boolean;
  model_id: ModelId;
  input_mode: InputMode;
  dataset_id?: string;
  task_type?: TaskType | string;
  total_records: number;
  inference_latency_ms: number;
  latency_ms_per_sample: number;
  predictions: Array<{
    prediction: string;
    predicted_label: number;
    is_intrusion: boolean;
    attack_probability: number;
    client_probabilities?: Record<string, number> | null;
    class_probabilities?: Record<string, number> | null;
  }>;
}

export interface ReplayStartRequest {
  model_id: ModelId;
  source_dataset: SourceDataset;
  input_mode: InputMode;
  batch_size: number;
  interval_ms: number;
  max_records?: number | null;
  /** Keep streaming: start again from the first row at the end of the file. */
  continuous?: boolean;
}

export interface EvaluationSummary {
  evaluated_records: number;
  true_positive: number;
  false_positive: number;
  true_negative: number;
  false_negative: number;
}

export interface ReplayStatusResponse {
  success: boolean;
  status: ReplayState;
  is_running: boolean;
  termination_pending: boolean;
  status_detail: string | null;
  model_id: string | null;
  source_dataset: string | null;
  input_mode: string | null;
  batch_size: number | null;
  interval_ms: number | null;
  max_records: number | null;
  continuous?: boolean;
  passes_completed?: number;
  processed_count: number;
  normal_count: number;
  attack_alert_count: number;
  severity_breakdown?: {
    high: number;
    medium: number;
  } | null;
  error_count: number;
  last_error: string | null;
  started_at: string | null;
  stopped_at: string | null;
  timestamp_source: string;
  simulation_note: string;
  evaluation_summary: EvaluationSummary | null;
}

export interface PredictionEventItem {
  event_id: string;
  batch_id: string;
  record_index: number;
  timestamp: string;
  timestamp_source: string;
  timestamp_scope: string;
  model_id: string;
  prediction: "Normal" | "Attack";
  predicted_label: 0 | 1;
  attack_probability: number;
  inference_latency_ms: number;
  inference_latency_scope: string;
}

export interface ReplayEventsResponse {
  success: boolean;
  total_buffered: number;
  returned_count: number;
  max_buffer_size: number;
  timestamp_source: string;
  timestamp_scope: string;
  inference_latency_scope: string;
  events: PredictionEventItem[];
}

export interface AlertItem {
  alert_id: string;
  event_id: string;
  batch_id: string;
  record_index: number;
  timestamp: string;
  timestamp_source: string;
  timestamp_scope: string;
  model_id: string;
  prediction: "Attack";
  attack_probability: number;
  severity: "high" | "medium";
  inference_latency_ms: number;
  inference_latency_scope: string;
}

export interface ReplayAlertsResponse {
  success: boolean;
  total_buffered: number;
  returned_count: number;
  max_buffer_size: number;
  timestamp_source: string;
  timestamp_scope: string;
  inference_latency_scope: string;
  alerts: AlertItem[];
}

export interface SystemMonitoringResponse {
  success: boolean;
  measurement_scope: string;
  note: string;
  cpu_usage_percent: number;
  ram_usage_percent: number;
  ram_used_bytes: number;
  ram_used_mb: number;
  ram_available_bytes: number;
  ram_available_mb: number;
  ram_total_mb: number;
  backend_uptime_seconds: number;
}


export interface FederatedRunSummary {
  key: string;
  dataset: string;
  task: "binary" | "multiclass";
  partition: "iid" | "non_iid";
  epsilon: string;
  achieved_epsilon: number | string;
  secure_aggregation: string;
  accuracy: number;
  f1: number | null;
  macro_f1: number | null;
  roc_auc: number | null;
  per_class_f1: Record<string, number>;
  model_file_kb: number;
  wall_time_sec: number;
  seed?: number;
}

export interface FederatedLightGBMResponse {
  success: boolean;
  source_files: string[];
  experiments: {
    headline_epsilon: string;
    runs: FederatedRunSummary[];
    [key: string]: unknown;
  } | null;
  edge_efficiency: Record<string, unknown> | null;
}
