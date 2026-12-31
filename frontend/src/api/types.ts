/**
 * PURPOSE: Describes the data that the website sends to the backend and gets back.
 * WHY:     TypeScript then finds a wrong field name before the website runs.
 * HOW:     The Python side of the same data is in backend/schemas/. Change both together.
 */
export type DatasetId = "wustl_ehms" | "ecu_ioht" | "ciciomt2024";
export type TaskType = "binary" | "multiclass";
export type ModelId = string;
export type InputMode = "raw_wustl" | "raw_dataset";
export type SourceDataset =
  | "all_datasets_test"
  | "wustl_raw_test"
  | "wustl_raw"
  | "ecu_ioht_raw_test"
  | "ciciomt2024_raw_test";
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

/** One record: the name of every feature with its value. */
export type FeatureObject = Record<string, string | number>;

/** Real test records of each dataset. Only WUSTL has "missed": an attack that the main model does not find. */
export interface SamplesResponse {
  success: boolean;
  samples: Record<DatasetId, { normal: FeatureObject; attack: FeatureObject; missed?: FeatureObject }>;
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
}

export interface EvaluationSummary {
  evaluated_records: number;
  true_positive: number;
  false_positive: number;
  true_negative: number;
  false_negative: number;
}

export interface DatasetReplayCounts extends EvaluationSummary {
  processed_count: number;
  normal_count: number;
  attack_alert_count: number;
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
  per_dataset: Partial<Record<DatasetId, DatasetReplayCounts>>;
}

export interface PredictionEventItem {
  event_id: string;
  batch_id: string;
  record_index: number;
  timestamp: string;
  timestamp_source: string;
  timestamp_scope: string;
  model_id: string;
  dataset_id: DatasetId;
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

export type Partition = "iid" | "non_iid";

export interface PrivacyPoint {
  epsilon: string;
  attack_f1: number;
  macro_f1: number;
}

export interface EdgeMeasurement {
  method: string;
  model_size_kb: number;
  latency_ms: number;
}

export interface DashboardDataset {
  dataset_id: DatasetId;
  display_name: string;
  num_features: number;
  total_records: number;
  train_records: number;
  test_records: number;
  detector: {
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    roc_auc: number;
    fpr: number;
    confusion_matrix: {
      true_negative: number;
      false_positive: number;
      false_negative: number;
      true_positive: number;
    };
    /** The scores above are the average of this many training runs. */
    runs: number;
    /** F1 score of the worst and the best run. */
    lowest: number;
    highest: number;
  };
  per_attack: Array<{ name: string; test_records: number; detection_rate: number }>;
  attack_f1_by_method: { centralized: number; federated: number; federated_private: number };
  privacy: Record<Partition, PrivacyPoint[]>;
  edge: EdgeMeasurement[];
}

export interface DashboardResponse {
  success: boolean;
  headline_epsilon: string;
  datasets: DashboardDataset[];
  /** null means that the dataset does not contain this attack. */
  attack_vectors: Array<{
    attack: string;
    results: Partial<Record<DatasetId, { test_records: number; detection_rate: number } | null>>;
  }>;
}
