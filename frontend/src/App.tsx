import { useCallback, useEffect, useRef, useState } from "react";
import { apiClient, ApiError } from "./api/client";
import type { HealthResponse, UserRole } from "./api/types";
import { Layout } from "./components/Layout";
import { AuthProvider, isValidUserRole, useAuth } from "./context/AuthContext";
import { RouterProvider, useRouter } from "./context/RouterContext";
import { AccessDeniedPage } from "./pages/AccessDeniedPage";
import { LoginPage } from "./pages/LoginPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PredictPage } from "./pages/PredictPage";
import { PrivacyPage } from "./pages/PrivacyPage";
import { ReplayPage } from "./pages/ReplayPage";
import { ResultsPage } from "./pages/ResultsPage";
import { SystemPage } from "./pages/SystemPage";

export interface AppProps {
  initialPath?: string;
}

const ROUTE_ALLOWED_ROLES: Record<string, readonly UserRole[]> = {
  "/overview": ["admin", "analyst", "viewer"],
  "/replay": ["admin", "analyst", "viewer"],
  "/predict": ["admin", "analyst"],
  "/privacy": ["admin", "analyst", "viewer"],
  "/results": ["admin", "analyst", "viewer"],
  "/system": ["admin"],
};

function AppContent() {
  const { pathname, navigate } = useRouter();
  const { isAuthenticated, isInitializing, role, logout } = useAuth();

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [healthChecking, setHealthChecking] = useState(false);
  const healthCtrlRef = useRef<AbortController | null>(null);

  const checkHealth = useCallback(() => {
    if (healthCtrlRef.current) {
      healthCtrlRef.current.abort();
    }
    const controller = new AbortController();
    healthCtrlRef.current = controller;
    setHealthChecking(true);

    apiClient
      .getHealth(controller.signal)
      .then((res) => {
        if (controller.signal.aborted) return;
        setHealth(res);
        setHealthError(null);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setHealth(null);
        setHealthError(err instanceof ApiError ? err.detailText : "Backend unreachable.");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setHealthChecking(false);
        }
      });
  }, []);

  useEffect(() => {
    checkHealth();
    return () => {
      if (healthCtrlRef.current) {
        healthCtrlRef.current.abort();
      }
    };
  }, [checkHealth]);

  const validRole = isValidUserRole(role) ? role : null;

  useEffect(() => {
    if (isInitializing) return;

    if (isAuthenticated && !validRole) {
      logout("Session role could not be verified. Please sign in again.");
      if (pathname !== "/login") {
        navigate("/login", { replace: true });
      }
      return;
    }

    if (!isAuthenticated || !validRole) {
      if (pathname !== "/login") {
        navigate("/login", { replace: true });
      }
      return;
    }

    if (pathname === "/" || pathname === "/login") {
      navigate("/overview", { replace: true });
      return;
    }

    const knownRoutes = ["/overview", "/replay", "/predict", "/privacy", "/results", "/system", "/access-denied"];
    if (!knownRoutes.includes(pathname)) {
      navigate("/overview", { replace: true });
    }
  }, [isInitializing, isAuthenticated, validRole, pathname, navigate, logout]);

  if (isInitializing) {
    return (
      <div
        className="login-shell"
        role="status"
        aria-live="polite"
        style={{ alignItems: "center", justifyContent: "center" }}
      >
        <div className="card" style={{ maxWidth: 380, textAlign: "center" }}>
          <h1 className="page-title">IoMT Intrusion Detection System</h1>
          <p className="muted-text">Verifying authenticated session...</p>
        </div>
      </div>
    );
  }

  if (!isAuthenticated || !validRole) {
    return (
      <LoginPage
        health={health}
        healthError={healthError}
        healthChecking={healthChecking}
        onRetryHealth={checkHealth}
      />
    );
  }

  const effectivePath =
    pathname === "/" || pathname === "/login"
      ? "/overview"
      : ["/overview", "/replay", "/predict", "/privacy", "/results", "/system", "/access-denied"].includes(pathname)
      ? pathname
      : "/overview";

  const renderProtectedPage = () => {
    if (effectivePath === "/access-denied") {
      return (
        <AccessDeniedPage
          attemptedPath="/access-denied"
          requiredRolesLabel="Authorized Role"
        />
      );
    }

    const allowedRoles = ROUTE_ALLOWED_ROLES[effectivePath];
    if (allowedRoles && !allowedRoles.includes(validRole)) {
      const requiredLabel =
        effectivePath === "/system" ? "Administrator (admin)" : "Admin or Analyst";
      return (
        <AccessDeniedPage
          attemptedPath={effectivePath}
          requiredRolesLabel={requiredLabel}
        />
      );
    }

    switch (effectivePath) {
      case "/replay":
        return <ReplayPage />;
      case "/predict":
        return <PredictPage />;
      case "/privacy":
        return <PrivacyPage />;
      case "/results":
        return (
          <ResultsPage
            health={health}
            healthError={healthError}
            healthChecking={healthChecking}
            onRetryHealth={checkHealth}
          />
        );
      case "/system":
        return <SystemPage health={health} healthError={healthError} />;
      case "/overview":
      default:
        return (
          <OverviewPage
            health={health}
            healthError={healthError}
            healthChecking={healthChecking}
            onRetryHealth={checkHealth}
          />
        );
    }
  };

  const pageTitleOverride =
    effectivePath === "/access-denied" ||
    (ROUTE_ALLOWED_ROLES[effectivePath] &&
      !ROUTE_ALLOWED_ROLES[effectivePath].includes(validRole))
      ? "403 — Access Denied"
      : undefined;

  return (
    <Layout
      health={health}
      healthError={healthError}
      healthChecking={healthChecking}
      onRetryHealth={checkHealth}
      pageTitle={pageTitleOverride}
    >
      {renderProtectedPage()}
    </Layout>
  );
}

export function App({ initialPath }: AppProps = {}) {
  return (
    <RouterProvider initialPath={initialPath}>
      <AuthProvider>
        <AppContent />
      </AuthProvider>
    </RouterProvider>
  );
}

export default App;
