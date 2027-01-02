import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  apiClient,
  ApiError,
  DEFAULT_API_BASE_URL,
  parseFeaturePayload,
  resolveSafeApiBaseUrl,
  validateReplayStartInput,
} from "../api/client";
import type {
  DashboardResponse,
  DatasetId,
  DatasetReplayCounts,
  PredictionEventItem,
  ReplayStatusResponse,
  SamplesResponse,
  UserRole,
} from "../api/types";
import { App } from "../App";
import { AuthProvider } from "../context/AuthContext";
import { RouterProvider } from "../context/RouterContext";
import { PredictPage } from "../pages/PredictPage";
import { ReplayPage } from "../pages/ReplayPage";
import { SystemPage } from "../pages/SystemPage";
// A saved answer of GET /metrics/dashboard.
import dashboard from "./fixtures/dashboard.json";
// The same file that the backend sends.
import samples from "../../../dataset/processed/sample_records.json";

const SESSION_TOKEN_KEY = "iomt_soc_access_token";

function mockHealthyStartup() {
  vi.spyOn(apiClient, "getHealth").mockResolvedValue({
    success: true,
    status: "healthy",
    models_loaded: true,
    loaded_models: ["wustl_ehms__fedlgbm_secagg_dp"],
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

function mockOverviewApis() {
  mockHealthyStartup();
  vi.spyOn(apiClient, "getDashboard").mockResolvedValue(dashboard as unknown as DashboardResponse);
}

function mockSampleRecords() {
  vi.spyOn(apiClient, "getSamples").mockResolvedValue({ success: true, samples } as SamplesResponse);
}

const NO_COUNTS: DatasetReplayCounts = {
  processed_count: 0,
  normal_count: 0,
  attack_alert_count: 0,
  evaluated_records: 0,
  true_positive: 0,
  false_positive: 0,
  true_negative: 0,
  false_negative: 0,
};

const IDLE_REPLAY: ReplayStatusResponse = {
  success: true,
  status: "stopped",
  is_running: false,
  termination_pending: false,
  status_detail: null,
  model_id: "all_datasets__fedlgbm_secagg_dp",
  source_dataset: "all_datasets_test",
  input_mode: "raw_dataset",
  batch_size: 20,
  interval_ms: 300,
  max_records: null,
  processed_count: 0,
  normal_count: 0,
  attack_alert_count: 0,
  error_count: 0,
  last_error: null,
  started_at: null,
  stopped_at: null,
  timestamp_source: "replay_application_clock",
  simulation_note: "Recorded traffic.",
  evaluation_summary: null,
  per_dataset: {},
};

function replayEvent(index: number, dataset_id: DatasetId, attack_probability: number): PredictionEventItem {
  const isAttack = attack_probability >= 0.5;
  return {
    event_id: `event-${index}`,
    batch_id: "batch-1",
    record_index: index,
    timestamp: "2026-12-02T10:00:01Z",
    timestamp_source: "replay_application_clock",
    timestamp_scope: "batch",
    model_id: `${dataset_id}__fedlgbm_secagg_dp`,
    dataset_id,
    prediction: isAttack ? "Attack" : "Normal",
    predicted_label: isAttack ? 1 : 0,
    attack_probability,
    inference_latency_ms: 0.4,
    inference_latency_scope: "batch_amortized_per_sample",
  };
}

function mockReplayEvents(events: PredictionEventItem[]) {
  vi.spyOn(apiClient, "getReplayEvents").mockResolvedValue({
    success: true,
    total_buffered: events.length,
    returned_count: events.length,
    max_buffer_size: 500,
    timestamp_source: "replay_application_clock",
    timestamp_scope: "batch",
    inference_latency_scope: "batch_amortized_per_sample",
    events,
  });
}

function mockIdleReplayApis() {
  vi.spyOn(apiClient, "getReplayStatus").mockResolvedValue(IDLE_REPLAY);
  mockReplayEvents([]);
}

const DATASET_NAMES = ["WUSTL-EHMS-2020", "ECU-IoHT", "CICIoMT2024"];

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
      model_id: "wustl_ehms__federated_iid",
      source_dataset: "wustl_raw",
      input_mode: "raw_dataset",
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
    expect(resolveSafeApiBaseUrl("same-origin")).toBe(`${window.location.origin}/api`);
    expect(resolveSafeApiBaseUrl("https://soc.hospital.local/")).toBe("https://soc.hospital.local");

    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue({
      ok: true,
      status: 200,
      text: async () =>
        JSON.stringify({
          success: true,
          total_buffered: 0,
          returned_count: 0,
          max_buffer_size: 500,
          events: [],
        }),
    } as Response);
    await apiClient.getReplayEvents(9999);
    expect(fetchSpy).toHaveBeenCalledWith(
      `${DEFAULT_API_BASE_URL}/replay/events?limit=500`,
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

  it("shows a card, the scores and the attacks of all three datasets on the Overview", async () => {
    mockAuthenticatedSession("admin");
    mockOverviewApis();

    render(<App initialPath="/overview" />);
    await waitFor(() => expect(screen.getAllByRole("article")).toHaveLength(3));
    for (const name of DATASET_NAMES) {
      const heading = screen.getByRole("heading", { name });
      const card = heading.closest("article") as HTMLElement;
      expect(within(card).getByText("Attacks found")).toBeTruthy();
      expect(within(card).getByText(/Hardest attack/)).toBeTruthy();
      expect(screen.getByRole("img", { name: new RegExp(`^${name}, Recall: `) })).toBeTruthy();
    }
    // ECU-IoHT has no injection attack. The page must say so and not show 0%.
    expect(screen.getAllByText("Not in this dataset").length).toBeGreaterThanOrEqual(1);
    // The weak spoofing result has a warning and a reason.
    expect(screen.getByLabelText("Weak result").closest("td")?.textContent).toMatch(/5\.2%.*known limit/);
    expect(screen.queryByRole("region", { name: "What privacy costs" })).toBeNull();
  });

  it("shows every percentage on the Overview with one decimal place", async () => {
    mockAuthenticatedSession("admin");
    mockOverviewApis();

    const { container } = render(<App initialPath="/overview" />);
    await screen.findByRole("region", { name: "One dataset in detail" });
    const texts = [...container.querySelectorAll("main text, main td, main .bar-value, main .weak-spot, main p")];
    const numbers = texts.flatMap((node) => node.textContent?.match(/[\d.]+(?=%)/g) ?? []);
    expect(numbers.length).toBeGreaterThan(20);
    for (const number of numbers) expect(number).toMatch(/^\d+\.\d$/);
    for (const node of container.querySelectorAll(".column-value")) expect(node.textContent).toMatch(/^\d+\.\d$/);
  });

  it("explains the system in four steps, and a click shows one step", async () => {
    mockAuthenticatedSession("viewer");
    mockOverviewApis();

    render(<App initialPath="/overview" />);
    const flow = await screen.findByRole("region", { name: "How the system works" });
    const steps = within(flow).getAllByRole("listitem").map((item) => within(item).getByRole("button"));
    expect(steps).toHaveLength(4);
    expect(steps[0].getAttribute("aria-current")).toBe("step");
    fireEvent.click(steps[2]);
    expect(steps[2].getAttribute("aria-current")).toBe("step");
    expect(steps[0].getAttribute("aria-current")).toBeNull();
    expect(within(flow).getByRole("button", { name: "Play the steps" })).toBeTruthy();
    expect(within(flow).getByText(/Flower simulates the three gateways on one computer/)).toBeTruthy();
  });

  it("switches the detail view to another dataset", async () => {
    mockAuthenticatedSession("viewer");
    mockOverviewApis();

    render(<App initialPath="/overview" />);
    const detail = await screen.findByRole("region", { name: "One dataset in detail" });
    expect(within(detail).getByText("Data alteration (injection)")).toBeTruthy();
    fireEvent.click(within(detail).getByRole("button", { name: "ECU-IoHT" }));
    expect(within(detail).getByText("Smurf flood")).toBeTruthy();
    expect(within(detail).queryByText("Data alteration (injection)")).toBeNull();
  });

  it("offers to try again when the results could not be loaded", async () => {
    mockAuthenticatedSession("viewer");
    mockHealthyStartup();
    const spy = vi
      .spyOn(apiClient, "getDashboard")
      .mockRejectedValueOnce(new ApiError(503, "down", "Results are missing."))
      .mockResolvedValue(dashboard as unknown as DashboardResponse);

    render(<App initialPath="/overview" />);
    await waitFor(() => expect(screen.getByText("Results are missing.")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(screen.getAllByRole("article")).toHaveLength(3));
    expect(spy).toHaveBeenCalledTimes(2);
  });

  it("follows a running replay until it ends, counts per dataset and escapes text of the backend", async () => {
    mockAuthenticatedSession("admin");
    const running: ReplayStatusResponse = {
      ...IDLE_REPLAY,
      status: "running",
      is_running: true,
      max_records: 20,
      processed_count: 10,
      last_error: '<script>alert("xss")</script>',
    };
    vi.spyOn(apiClient, "getReplayStatus")
      .mockResolvedValueOnce(running)
      .mockResolvedValue({
        ...running,
        status: "completed",
        is_running: false,
        processed_count: 20,
        attack_alert_count: 7,
        per_dataset: {
          wustl_ehms: { ...NO_COUNTS, processed_count: 12, evaluated_records: 12, true_negative: 12 },
          ecu_ioht: {
            ...NO_COUNTS,
            processed_count: 8,
            attack_alert_count: 7,
            evaluated_records: 8,
            true_positive: 7,
            false_negative: 1,
          },
        },
      });
    mockReplayEvents([replayEvent(1, "ecu_ioht", 0.91), replayEvent(0, "wustl_ehms", 0.1)]);

    const { container } = render(
      <RouterProvider initialPath="/replay">
        <AuthProvider>
          <ReplayPage />
        </AuthProvider>
      </RouterProvider>
    );
    await waitFor(() => expect(screen.getByText("Running")).toBeTruthy());
    expect(container.querySelector("script")).toBeNull();
    // One moving dot per record: the first ends at Attack (y = 144), the second at Normal (y = 56).
    await waitFor(() => expect(container.querySelectorAll(".traffic-dot")).toHaveLength(2));
    const ends = [...container.querySelectorAll<SVGElement>(".traffic-dot")].map((dot) => dot.style.getPropertyValue("--to"));
    expect(ends).toEqual(["144px", "56px"]);
    expect(screen.getByText(/<script>alert\("xss"\)<\/script>/)).toBeTruthy();

    await waitFor(() => expect(screen.getByText("Finished")).toBeTruthy(), { timeout: 2500 });
    expect(screen.getByRole("progressbar").getAttribute("aria-valuenow")).toBe("100");
    expect(screen.getByText("7 of 8")).toBeTruthy();
    expect(screen.getByText("87.5%")).toBeTruthy();
    expect(screen.getAllByRole("article")).toHaveLength(2);

    expect(screen.getAllByRole("row")).toHaveLength(3);
    fireEvent.click(screen.getByRole("button", { name: "Attacks" }));
    expect(screen.getAllByRole("row")).toHaveLength(2);
    expect(screen.getByText("Attack, high alert")).toBeTruthy();
  });

  it("starts the replay with all three datasets, or with the chosen one", async () => {
    mockAuthenticatedSession("admin");
    mockHealthyStartup();
    mockIdleReplayApis();
    const startSpy = vi.spyOn(apiClient, "startReplay").mockResolvedValue(IDLE_REPLAY);

    render(<App initialPath="/replay" />);
    await waitFor(() => expect(screen.getByText("Stopped")).toBeTruthy());
    const start = screen.getByRole("button", { name: "Start replay" }) as HTMLButtonElement;
    fireEvent.click(start);
    await waitFor(() => expect(start.disabled).toBe(false));
    expect(startSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ model_id: "all_datasets__fedlgbm_secagg_dp", source_dataset: "all_datasets_test" })
    );

    fireEvent.click(screen.getByRole("button", { name: "WUSTL-EHMS-2020" }));
    fireEvent.change(screen.getByLabelText("Records"), { target: { value: "all" } });
    fireEvent.click(start);
    await waitFor(() => expect(startSpy).toHaveBeenCalledTimes(2));
    expect(startSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({
        model_id: "wustl_ehms__fedlgbm_secagg_dp",
        source_dataset: "wustl_raw_test",
        input_mode: "raw_wustl",
        max_records: null,
      })
    );
  });

  it("shows which models are ready on the System page and shows errors", async () => {
    vi.spyOn(apiClient, "getSystemMonitoring").mockRejectedValue(new Error("down"));
    render(
      <SystemPage
        health={{
          success: true,
          status: "healthy",
          models_loaded: true,
          loaded_models: ["wustl_ehms__fedlgbm_secagg", "wustl_ehms__multiclass__fedlgbm_secagg", "ecu_ioht__fedlgbm_secagg"],
          model_load_error: null,
          uptime_seconds: 1,
        }}
      />
    );
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());
    expect(screen.getByText("Both ready")).toBeTruthy();
    expect(screen.getByText("1 of 2 ready")).toBeTruthy();
    expect(screen.getByText(/not from a medical device/i)).toBeTruthy();
  });

  it("checks one record from each dataset with the main model of that dataset", async () => {
    mockSampleRecords();
    const spy = vi.spyOn(apiClient, "predictSingle").mockImplementation(async (request) => ({
      success: true,
      model_id: request.model_id,
      input_mode: request.input_mode,
      prediction: "Attack",
      predicted_label: 1,
      is_intrusion: true,
      attack_probability: 0.875,
      inference_latency_ms: 2.5,
    }));
    render(<PredictPage />);
    await waitFor(() => expect(apiClient.getSamples).toHaveBeenCalled());
    fireEvent.click(await screen.findByRole("button", { name: "Check attack records" }));
    await waitFor(() => expect(screen.getAllByText("87.5%")).toHaveLength(3));
    expect(spy.mock.calls.map(([request]) => [request.model_id, request.input_mode])).toEqual([
      ["wustl_ehms__fedlgbm_secagg_dp", "raw_wustl"],
      ["ecu_ioht__fedlgbm_secagg_dp", "raw_dataset"],
      ["ciciomt2024__fedlgbm_secagg_dp", "raw_dataset"],
    ]);
  });

  it("rejects bad JSON, loads the sample records and shows the answer", async () => {
    mockSampleRecords();
    render(<PredictPage />);
    const record = screen.getByLabelText(/Record with 31 features/i) as HTMLTextAreaElement;
    await waitFor(() => expect(record.value).not.toBe("")); // starts with an attack sample
    fireEvent.change(record, { target: { value: "{bad json" } });
    fireEvent.click(screen.getByRole("button", { name: "Check record" }));
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: "Load attack sample" }));
    const attack = record.value;
    expect(Object.keys(JSON.parse(attack))).toHaveLength(31);
    fireEvent.change(screen.getByLabelText("Total load (bits/s)"), { target: { value: "123.5" } });
    expect(JSON.parse(record.value)).toEqual({ ...JSON.parse(attack), Load: 123.5 });
    fireEvent.click(screen.getByRole("button", { name: "Load hidden attack" }));
    expect(record.value).not.toEqual(attack);

    const spy = vi.spyOn(apiClient, "predictSingle").mockResolvedValueOnce({
      success: true,
      model_id: "wustl_ehms__fedlgbm_secagg_dp",
      input_mode: "raw_wustl",
      prediction: "Normal",
      predicted_label: 0,
      is_intrusion: false,
      attack_probability: 0.125,
      inference_latency_ms: 2.5,
    });
    fireEvent.click(screen.getByRole("button", { name: "Check record" }));
    await waitFor(() => expect(screen.getByText("12.5%")).toBeTruthy());
    expect(screen.getByText(/really is a spoofing attack/i)).toBeTruthy();
    expect(spy).toHaveBeenCalledWith(
      expect.objectContaining({ model_id: "wustl_ehms__fedlgbm_secagg_dp", input_mode: "raw_wustl" })
    );
  });

  it("checks a list of records together", async () => {
    mockSampleRecords();
    render(<PredictPage />);
    const spy = vi.spyOn(apiClient, "predictBatch").mockResolvedValueOnce({
      success: true,
      model_id: "wustl_ehms__fedlgbm_secagg_dp",
      input_mode: "raw_wustl",
      total_records: 2,
      inference_latency_ms: 4.2,
      latency_ms_per_sample: 2.1,
      predictions: [
        { prediction: "Normal", predicted_label: 0, is_intrusion: false, attack_probability: 0.1 },
        { prediction: "Attack", predicted_label: 1, is_intrusion: true, attack_probability: 0.9 },
      ],
    });
    fireEvent.change(screen.getByLabelText(/Record with 31 features/i), {
      target: { value: '[{"Temp": 0.1}, {"Temp": 0.9}]' },
    });
    fireEvent.click(screen.getByRole("button", { name: "Check record" }));
    await waitFor(() => expect(screen.getByText("1 of 2 records are attacks")).toBeTruthy());
    expect(spy).toHaveBeenCalledTimes(1);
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
    const metricsSpy = vi.spyOn(apiClient, "getDashboard");

    render(<App initialPath="/overview" />);
    await waitFor(() => expect(screen.getByRole("heading", { name: "Sign in" })).toBeTruthy());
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
      if (url.endsWith("/metrics/dashboard")) {
        return { ok: true, status: 200, text: async () => JSON.stringify(dashboard) } as Response;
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

    const protectedCall = fetchSpy.mock.calls.find(([url]) => String(url).endsWith("/metrics/dashboard"));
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
      expect(screen.getByText(/Demo accounts are switched off/i)).toBeTruthy()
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
    await waitFor(() => expect(screen.getByRole("heading", { name: "Sign in" })).toBeTruthy());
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
              loaded_models: ["wustl_ehms__fedlgbm_secagg_dp"],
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
      expect(screen.getByText(/Your session has ended/)).toBeTruthy()
    );
    expect(window.sessionStorage.getItem(SESSION_TOKEN_KEY)).toBeNull();
    unmount();

    // Analyst visiting /system stays authenticated and sees 403 Access Denied
    vi.restoreAllMocks();
    mockAuthenticatedSession("analyst");
    mockHealthyStartup();
    const sysSpy = vi.spyOn(apiClient, "getSystemMonitoring");
    render(<App initialPath="/system" />);
    await waitFor(() => expect(screen.getAllByText(/Access denied/i).length).toBeGreaterThanOrEqual(1));
    expect(sysSpy).not.toHaveBeenCalled();
    expect(window.sessionStorage.getItem(SESSION_TOKEN_KEY)).toBe("jwt-analyst-token");
  });

  it("enforces role-specific navigation visibility, disabled Analyst replay controls, and read-only Viewer mode", async () => {
    // 1. Analyst role: sees Overview, Replay, Prediction Lab; hides System Monitoring; replay controls are disabled
    mockAuthenticatedSession("analyst");
    mockHealthyStartup();
    mockIdleReplayApis();

    const analystRender = render(<App initialPath="/replay" />);
    await waitFor(() => expect(screen.getByText("Stopped")).toBeTruthy());
    expect(screen.getByRole("button", { name: /^Overview$/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /^Prediction Lab$/i })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^System Monitoring$/i })).toBeNull();

    const startBtn = screen.getByRole("button", { name: /Start Replay/i }) as HTMLButtonElement;
    expect(startBtn.disabled).toBe(true);
    expect(screen.getByText(/Only an admin can start or stop/i)).toBeTruthy();
    analystRender.unmount();

    // 2. Viewer role: hides Prediction Lab & System Monitoring; replay controls are disabled; blocks /predict with 403
    window.sessionStorage.clear();
    mockAuthenticatedSession("viewer");
    mockHealthyStartup();
    mockIdleReplayApis();

    const viewerReplay = render(<App initialPath="/replay" />);
    await waitFor(() => expect(screen.getByText(/Only an admin can start or stop/i)).toBeTruthy());
    expect(screen.queryByRole("button", { name: /^Prediction Lab$/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /^System Monitoring$/i })).toBeNull();
    expect((screen.getByRole("button", { name: /Start Replay/i }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: /^Stop$/i }) as HTMLButtonElement).disabled).toBe(true);
    viewerReplay.unmount();

    window.sessionStorage.clear();
    mockAuthenticatedSession("viewer");
    mockHealthyStartup();
    render(<App initialPath="/predict" />);
    await waitFor(() => expect(screen.getAllByText(/Access denied/i).length).toBeGreaterThanOrEqual(1));
  });

  it("opens and closes the navigation menu on small screens", async () => {
    mockAuthenticatedSession("admin");
    mockOverviewApis();

    render(<App initialPath="/overview" />);
    expect((await screen.findByText("Connected")).textContent).not.toMatch(/models/);
    const openMenuBtn = await screen.findByRole("button", { name: /Open navigation menu/i });
    fireEvent.click(openMenuBtn);
    expect(openMenuBtn.getAttribute("aria-expanded")).toBe("true");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(openMenuBtn.getAttribute("aria-expanded")).toBe("false");
  });

  it("names the attack type of another dataset on the Prediction page", async () => {
    mockAuthenticatedSession("analyst");
    mockHealthyStartup();
    mockSampleRecords();
    const predictSpy = vi.spyOn(apiClient, "predictSingle").mockResolvedValue({
      success: true,
      model_id: "ciciomt2024__multiclass__fedlgbm_secagg_dp",
      input_mode: "raw_dataset",
      dataset_id: "ciciomt2024",
      task_type: "multiclass",
      prediction: "DDoS_DoS",
      predicted_label: 1,
      is_intrusion: true,
      attack_probability: 0.991,
      inference_latency_ms: 1.2,
      class_probabilities: { Benign: 0.005, DDoS_DoS: 0.99, Recon: 0.005 },
    });

    render(<App initialPath="/predict" />);
    const form = await screen.findByRole("region", { name: "Your own record" });
    fireEvent.click(within(form).getByRole("button", { name: "CICIoMT2024" }));
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "multiclass" } });
    fireEvent.click(screen.getByRole("button", { name: "Load attack sample" }));
    fireEvent.click(screen.getByRole("button", { name: "Check record" }));

    await waitFor(() => expect(screen.getAllByText("DDoS or DoS flood").length).toBeGreaterThanOrEqual(1));
    expect(predictSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        model_id: "ciciomt2024__multiclass__fedlgbm_secagg_dp",
        input_mode: "raw_dataset",
      })
    );
  });

  it("shows the privacy scores and the training methods of all three datasets", async () => {
    mockAuthenticatedSession("viewer");
    mockOverviewApis();

    render(<App initialPath="/privacy" />);
    const table = await screen.findByRole("region", { name: "Scores at every privacy level" });
    for (const name of DATASET_NAMES) {
      expect(within(table).getAllByText(name)).toHaveLength(2);
    }
    expect(within(table).getByText("ε = 10 (main model)")).toBeTruthy();
    // The main WUSTL score on this page is the same as on the Overview.
    expect(within(table).getAllByText("62.1%")).toHaveLength(1);
    expect(screen.getByRole("img", { name: "All data in one place, WUSTL-EHMS-2020: 52.4%" })).toBeTruthy();
  });
});
