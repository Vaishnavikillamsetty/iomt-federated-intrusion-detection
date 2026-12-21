import { useEffect, useState } from "react";
import { Activity, Eye, EyeOff, Lock, RefreshCw, ShieldCheck } from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import type { HealthResponse } from "../api/types";
import { useAuth } from "../context/AuthContext";
import { useRouter } from "../context/RouterContext";
import { ErrorBanner } from "../components/ErrorBanner";

interface DemoAccountOption {
  label: string;
  roleLabel: string;
  email: string;
  password: string;
}

function getDemoOptionsFromEnv(): DemoAccountOption[] {
  const flag = String(import.meta.env.VITE_DEMO_AUTH_ENABLED ?? "").toLowerCase();
  if (flag !== "true" && flag !== "1") {
    return [];
  }
  const defs: Array<{ label: string; roleLabel: string; email?: string; password?: string }> = [
    {
      label: "Demo as Admin",
      roleLabel: "admin",
      email: import.meta.env.VITE_DEMO_ADMIN_EMAIL,
      password: import.meta.env.VITE_DEMO_ADMIN_PASSWORD,
    },
    {
      label: "Demo as Analyst",
      roleLabel: "analyst",
      email: import.meta.env.VITE_DEMO_ANALYST_EMAIL,
      password: import.meta.env.VITE_DEMO_ANALYST_PASSWORD,
    },
    {
      label: "Demo as Auditor",
      roleLabel: "viewer",
      email: import.meta.env.VITE_DEMO_VIEWER_EMAIL,
      password: import.meta.env.VITE_DEMO_VIEWER_PASSWORD,
    },
  ];
  return defs
    .filter((d): d is DemoAccountOption => Boolean(d.email && d.password))
    .map((d) => ({
      label: d.label,
      roleLabel: d.roleLabel,
      email: d.email,
      password: d.password,
    }));
}

interface LoginPageProps {
  health: HealthResponse | null;
  healthError: string | null;
  healthChecking: boolean;
  onRetryHealth: () => void;
}

export function LoginPage({
  health,
  healthError,
  healthChecking,
  onRetryHealth,
}: LoginPageProps) {
  const { login, authLoading, authNotice, clearAuthNotice } = useAuth();
  const { navigate } = useRouter();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [backendDemoEnabled, setBackendDemoEnabled] = useState<boolean | null>(null);

  const envDemoOptions = getDemoOptionsFromEnv();

  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .getAuthMode(controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) {
          setBackendDemoEnabled(Boolean(res.demo_auth_enabled));
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setBackendDemoEnabled(false);
        }
      });
    return () => controller.abort();
  }, []);

  const submitCredentials = async (targetEmail: string, targetPassword: string) => {
    setFormError(null);
    clearAuthNotice();
    const trimmedEmail = targetEmail.trim();
    if (!trimmedEmail || !trimmedEmail.includes("@")) {
      setFormError("Enter a valid account email address.");
      return;
    }
    if (!targetPassword) {
      setFormError("Password is required.");
      return;
    }

    try {
      await login(trimmedEmail, targetPassword);
      navigate("/overview", { replace: true });
    } catch (err: unknown) {
      setFormError(
        err instanceof ApiError ? err.detailText : "Unable to authenticate with backend."
      );
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await submitCredentials(email, password);
  };

  const handleDemoQuickFill = async (option: DemoAccountOption) => {
    setEmail(option.email);
    setPassword(option.password);
    await submitCredentials(option.email, option.password);
  };

  const demoAvailable = backendDemoEnabled === true && envDemoOptions.length > 0;
  const activeError = formError ?? authNotice;

  return (
    <div className="login-shell">
      <section className="login-left" aria-label="Platform Overview">
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <ShieldCheck size={22} className="brand-accent" aria-hidden="true" />
            <span style={{ fontSize: 16, fontWeight: 700, letterSpacing: "0.02em" }}>
              IoMT Intrusion Detection System (IDS)
            </span>
          </div>

          <h1 className="login-heading">
            Federated Learning using LightGBM and Flower Framework for Real-Time Intrusion Detection in IoMT
          </h1>
          <p className="muted-text" style={{ fontSize: 14, maxWidth: 560, lineHeight: 1.65 }}>
            IoMT means Internet of Medical Things: connected medical devices and sensors. This website shows an
            Intrusion Detection System (IDS) that finds DDoS, Data Injection and Man-in-the-Middle attacks on them.
            Each hospital edge gateway trains a LightGBM model on its own data, and the Flower framework combines
            them. Only model updates are shared, protected by Secure Aggregation (SecAgg+) and Differential
            Privacy (DP).
          </p>
          <div className="dataset-strip" style={{ marginTop: 12 }}>
            <span className="dataset-strip-label">Datasets:</span>
            <span className="dataset-chip main">WUSTL-EHMS-2020 (main)</span>
            <span className="dataset-chip">ECU-IoHT</span>
            <span className="dataset-chip">CICIoMT2024</span>
          </div>

          <div
            className="card"
            style={{ marginTop: 24, background: "var(--color-surface)", maxWidth: 520 }}
          >
            <div className="card-header-row">
              <span className="kpi-label">Backend connection</span>
              {healthError ? (
                <div className="btn-row">
                  <span className="badge badge-attack" title={healthError}>
                    Backend offline
                  </span>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    style={{ minHeight: 26, padding: "2px 8px", fontSize: 11 }}
                    disabled={healthChecking}
                    onClick={onRetryHealth}
                  >
                    <RefreshCw size={12} aria-hidden="true" />
                    {healthChecking ? "Retrying..." : "Retry"}
                  </button>
                </div>
              ) : health?.models_loaded ? (
                <span className="badge badge-normal">
                  <Activity size={12} aria-hidden="true" />
                  Online ({health.loaded_models.length} models loaded)
                </span>
              ) : (
                <span className="badge badge-warn">Checking...</span>
              )}
            </div>
            {healthError && (
              <p className="muted-text" style={{ color: "var(--color-attack-fg)" }}>
                {healthError}
              </p>
            )}
            <p className="muted-text">
              Backend: FastAPI (Python) on this computer. Frontend: React website.
            </p>
          </div>
        </div>

        <div className="scope-strip" role="note" style={{ maxWidth: 520 }}>
          <span>
            <strong>Note:</strong> this is a student research prototype. The live monitor plays back the
            recorded WUSTL-EHMS-2020 traffic, not a real hospital network. The 3 gateways are simulated by
            Flower on one computer.
          </span>
        </div>
      </section>

      <main className="login-right">
        <div className="login-card">
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
              <Lock size={16} className="brand-accent" aria-hidden="true" />
              <span className="kpi-label">Login</span>
            </div>
            <h2 style={{ margin: 0, fontSize: 18, fontWeight: 700 }}>Sign in</h2>
            <p className="muted-text" style={{ marginTop: 4 }}>
              Admin sees every page. Analyst can test records. Viewer can only look at results.
            </p>
          </div>

          {activeError && <ErrorBanner title="Authentication Error" message={activeError} />}

          <form onSubmit={handleSubmit} style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div className="field">
              <label htmlFor="login-email">Email Address</label>
              <input
                id="login-email"
                type="email"
                autoComplete="username"
                placeholder="operator@iomt-soc.local"
                value={email}
                disabled={authLoading}
                onChange={(e) => setEmail(e.target.value)}
                required
              />
            </div>

            <div className="field">
              <label htmlFor="login-password">Password</label>
              <div className="input-with-toggle">
                <input
                  id="login-password"
                  type={showPassword ? "text" : "password"}
                  autoComplete="current-password"
                  placeholder="Enter account password"
                  value={password}
                  disabled={authLoading}
                  onChange={(e) => setPassword(e.target.value)}
                  required
                />
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ flexShrink: 0 }}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  onClick={() => setShowPassword((prev) => !prev)}
                >
                  {showPassword ? <EyeOff size={15} aria-hidden="true" /> : <Eye size={15} aria-hidden="true" />}
                </button>
              </div>
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              style={{ width: "100%", minHeight: 38 }}
              disabled={authLoading}
            >
              {authLoading ? "Signing in..." : "Sign In"}
            </button>
          </form>

          <div
            style={{
              paddingTop: 14,
              borderTop: "1px solid var(--color-border)",
              display: "flex",
              flexDirection: "column",
              gap: 8,
            }}
          >
            <span className="kpi-label">Quick demo login (one click)</span>
            {backendDemoEnabled === null ? (
              <p className="muted-text">Checking server authentication mode...</p>
            ) : demoAvailable ? (
              <>
                <p className="muted-text">
                  Populates configured demo credentials and authenticates through{" "}
                  <span className="mono">POST /auth/login</span>.
                </p>
                <div className="btn-row" style={{ flexDirection: "column", alignItems: "stretch" }}>
                  {envDemoOptions.map((opt) => (
                    <button
                      key={opt.roleLabel}
                      type="button"
                      className="btn btn-secondary"
                      style={{ justifyContent: "space-between" }}
                      disabled={authLoading}
                      onClick={() => handleDemoQuickFill(opt)}
                    >
                      <span>{opt.label}</span>
                      <span className="badge badge-neutral mono">{opt.roleLabel.toUpperCase()}</span>
                    </button>
                  ))}
                </div>
              </>
            ) : (
              <div className="banner banner-info" role="note">
                <span>
                  Demo credentials are disabled in this environment. Sign in with provisioned
                  account credentials.
                </span>
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
