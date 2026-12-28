import type {
  AuthMeResponse,
  AuthModeResponse,
  BatchPredictionRequest,
  BatchPredictionResponse,
  EdgeProfileResponse,
  HealthResponse,
  InputMode,
  LoginRequest,
  LoginResponse,
  MetricsEfficiencyResponse,
  MetricsOverviewResponse,
  ModelsListResponse,
  MultiDatasetMetricsResponse,
  PrivacySweepResponse,
  FederatedLightGBMResponse,
  ReplayAlertsResponse,
  ReplayEventsResponse,
  ReplayStartRequest,
  ReplayStatusResponse,
  SinglePredictionRequest,
  SinglePredictionResponse,
  SourceDataset,
  SystemMonitoringResponse,
} from "./types";

export const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";
export const MAX_PREDICT_BATCH_SIZE = 500;
export const MAX_REPLAY_BATCH_SIZE = 100;

export const SOURCE_INPUT_MODE_MAP: Record<SourceDataset, InputMode> = {
  wustl_raw_test: "raw_wustl",
  wustl_processed_test: "prescaled_processed",
  wustl_raw: "raw_wustl",
};

export function resolveSafeApiBaseUrl(configured?: string | null): string {
  if (typeof configured === "string" && configured.trim().length > 0) {
    const cleaned = configured.trim().replace(/\/+$/, "");
    try {
      const parsed = new URL(cleaned);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return cleaned;
      }
    } catch {
      return DEFAULT_API_BASE_URL;
    }
  }
  return DEFAULT_API_BASE_URL;
}

export function getApiBaseUrl(): string {
  return resolveSafeApiBaseUrl(import.meta.env.VITE_API_BASE_URL);
}

function clampQueryLimit(limit: number, maxLimit: number): number {
  if (!Number.isFinite(limit)) return 50;
  return Math.max(1, Math.min(maxLimit, Math.trunc(limit)));
}

export class ApiError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly detailText: string;

  constructor(status: number, errorCode: string, detailText: string) {
    super(detailText || errorCode);
    this.name = "ApiError";
    this.status = status;
    this.errorCode = errorCode;
    this.detailText = detailText;
  }
}

function formatErrorDetail(detail: unknown): string {
  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (item && typeof item === "object" && "msg" in item) {
          const loc = Array.isArray((item as { loc?: unknown }).loc)
            ? (item as { loc: string[] }).loc.join(".")
            : "";
          return loc ? `${loc}: ${String((item as { msg: unknown }).msg)}` : String((item as { msg: unknown }).msg);
        }
        return JSON.stringify(item);
      })
      .join("; ");
  }
  if (detail && typeof detail === "object") {
    return JSON.stringify(detail);
  }
  return "Request failed.";
}

let authTokenAccessor: (() => string | null) | null = null;
let unauthorizedHandler: (() => void) | null = null;

export function setAuthTokenAccessor(accessor: (() => string | null) | null): void {
  authTokenAccessor = accessor;
}

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  unauthorizedHandler = handler;
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
  baseUrl: string = getApiBaseUrl(),
  authRequired = true
): Promise<T> {
  const token = authRequired && authTokenAccessor ? authTokenAccessor() : null;
  const authHeader: Record<string, string> =
    token && token.length > 0 ? { Authorization: `Bearer ${token}` } : {};

  const response = await fetch(`${baseUrl}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...authHeader,
      ...(options.headers || {}),
    },
  });

  const text = await response.text();
  let parsed: unknown = null;
  if (text.length > 0) {
    try {
      parsed = JSON.parse(text);
    } catch {
      if (!response.ok) {
        if (response.status === 401 && authRequired && unauthorizedHandler) {
          unauthorizedHandler();
        }
        throw new ApiError(response.status, "http_error", text);
      }
      throw new ApiError(response.status, "invalid_json", "Backend returned non-JSON response.");
    }
  }

  if (!response.ok) {
    if (response.status === 401 && authRequired && unauthorizedHandler) {
      unauthorizedHandler();
    }
    if (parsed && typeof parsed === "object") {
      const errObj = parsed as {
        error?: unknown;
        detail?: unknown;
        status?: unknown;
        model_load_error?: unknown;
      };
      const code = typeof errObj.error === "string" ? errObj.error : `http_${response.status}`;
      let detail: string;
      if (errObj.detail !== undefined) {
        detail = formatErrorDetail(errObj.detail);
      } else if (typeof errObj.model_load_error === "string" && errObj.model_load_error.trim().length > 0) {
        detail = `Backend unhealthy: ${errObj.model_load_error}`;
      } else if (errObj.status === "unhealthy") {
        detail = "Backend service is unhealthy (models not loaded).";
      } else {
        detail = formatErrorDetail(parsed);
      }
      throw new ApiError(response.status, code, detail);
    }
    throw new ApiError(response.status, `http_${response.status}`, response.statusText || "Request failed.");
  }

  return parsed as T;
}

/**
 * Usability-only client validation before sending replay config.
 * Backend Pydantic validation remains authoritative.
 */
export function validateReplayStartInput(req: ReplayStartRequest): string | null {
  if (SOURCE_INPUT_MODE_MAP[req.source_dataset] !== req.input_mode) {
    return `source_dataset '${req.source_dataset}' requires input_mode '${SOURCE_INPUT_MODE_MAP[req.source_dataset]}'.`;
  }
  if (!Number.isInteger(req.batch_size) || req.batch_size < 1 || req.batch_size > MAX_REPLAY_BATCH_SIZE) {
    return `Batch size must be an integer between 1 and ${MAX_REPLAY_BATCH_SIZE}.`;
  }
  if (!Number.isInteger(req.interval_ms) || req.interval_ms < 0 || req.interval_ms > 10000) {
    return "Interval must be an integer between 0 and 10000 ms.";
  }
  if (req.max_records !== undefined && req.max_records !== null) {
    if (!Number.isInteger(req.max_records) || req.max_records < 1) {
      return "Max records must be a positive integer.";
    }
  }
  return null;
}

/**
 * Usability-only JSON feature parser rejecting non-finite numbers and oversized batches.
 * Backend Pydantic/PreprocessingService remains authoritative.
 */
export function parseFeaturePayload(
  rawJson: string,
  expectBatch: boolean
): { data?: Record<string, unknown> | Array<Record<string, unknown>>; error?: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    return { error: "Input is not valid JSON (note: NaN/Infinity literals are invalid JSON)." };
  }

  const checkObject = (obj: unknown, label: string): string | null => {
    if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
      return `${label} must be a JSON object of feature key-value pairs.`;
    }
    const entries = Object.entries(obj as Record<string, unknown>);
    if (entries.length === 0) {
      return `${label} cannot be empty.`;
    }
    for (const [k, v] of entries) {
      if (typeof v === "number" && !Number.isFinite(v)) {
        return `${label} feature '${k}' must be finite.`;
      }
      if (
        typeof v === "string" &&
        ["nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"].includes(
          v.trim().toLowerCase()
        )
      ) {
        return `${label} feature '${k}' cannot be NaN or Infinity.`;
      }
    }
    return null;
  };

  if (expectBatch) {
    if (!Array.isArray(parsed) || parsed.length === 0) {
      return { error: "Batch input must be a non-empty JSON array of feature objects." };
    }
    if (parsed.length > MAX_PREDICT_BATCH_SIZE) {
      return { error: `Batch size ${parsed.length} exceeds maximum of ${MAX_PREDICT_BATCH_SIZE} records.` };
    }
    for (let i = 0; i < parsed.length; i += 1) {
      const err = checkObject(parsed[i], `Record[${i}]`);
      if (err) return { error: err };
    }
    return { data: parsed as Array<Record<string, unknown>> };
  }

  const err = checkObject(parsed, "Features");
  if (err) return { error: err };
  return { data: parsed as Record<string, unknown> };
}

export const apiClient = {
  getHealth: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<HealthResponse>("/health", { method: "GET", signal }, baseUrl, false),

  getAuthMode: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<AuthModeResponse>("/auth/mode", { method: "GET", signal }, baseUrl, false),

  login: (payload: LoginRequest, signal?: AbortSignal, baseUrl?: string) =>
    requestJson<LoginResponse>(
      "/auth/login",
      { method: "POST", body: JSON.stringify(payload), signal },
      baseUrl,
      false
    ),

  getAuthMe: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<AuthMeResponse>("/auth/me", { method: "GET", signal }, baseUrl, true),

  getModels: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<ModelsListResponse>("/models", { method: "GET", signal }, baseUrl),

  getMetricsOverview: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<MetricsOverviewResponse>("/metrics/overview", { method: "GET", signal }, baseUrl),

  getMetricsEfficiency: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<MetricsEfficiencyResponse>("/metrics/efficiency", { method: "GET", signal }, baseUrl),

  getMetricsDatasets: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<MultiDatasetMetricsResponse>("/metrics/datasets", { method: "GET", signal }, baseUrl),

  getMetricsPrivacy: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<PrivacySweepResponse>("/metrics/privacy", { method: "GET", signal }, baseUrl),

  getMetricsFederated: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<FederatedLightGBMResponse>("/metrics/federated", { method: "GET", signal }, baseUrl),

  getMetricsEdge: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<EdgeProfileResponse>("/metrics/edge", { method: "GET", signal }, baseUrl),

  getSystemMonitoring: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<SystemMonitoringResponse>("/monitoring/system", { method: "GET", signal }, baseUrl),

  predictSingle: (payload: SinglePredictionRequest, signal?: AbortSignal, baseUrl?: string) =>
    requestJson<SinglePredictionResponse>(
      "/predict",
      { method: "POST", body: JSON.stringify(payload), signal },
      baseUrl
    ),

  predictBatch: (payload: BatchPredictionRequest, signal?: AbortSignal, baseUrl?: string) =>
    requestJson<BatchPredictionResponse>(
      "/predict/batch",
      { method: "POST", body: JSON.stringify(payload), signal },
      baseUrl
    ),

  getReplayStatus: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<ReplayStatusResponse>("/replay/status", { method: "GET", signal }, baseUrl),

  startReplay: (payload: ReplayStartRequest, signal?: AbortSignal, baseUrl?: string) =>
    requestJson<ReplayStatusResponse>(
      "/replay/start",
      { method: "POST", body: JSON.stringify(payload), signal },
      baseUrl
    ),

  stopReplay: (signal?: AbortSignal, baseUrl?: string) =>
    requestJson<ReplayStatusResponse>("/replay/stop", { method: "POST", signal }, baseUrl),

  getReplayEvents: (limit = 50, signal?: AbortSignal, baseUrl?: string) =>
    requestJson<ReplayEventsResponse>(
      `/replay/events?limit=${clampQueryLimit(limit, 500)}`,
      { method: "GET", signal },
      baseUrl
    ),

  getReplayAlerts: (limit = 50, signal?: AbortSignal, baseUrl?: string) =>
    requestJson<ReplayAlertsResponse>(
      `/replay/alerts?limit=${clampQueryLimit(limit, 200)}`,
      { method: "GET", signal },
      baseUrl
    ),
};
