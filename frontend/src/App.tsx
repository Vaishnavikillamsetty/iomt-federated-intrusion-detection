import { useCallback, useEffect, useRef, useState } from "react";
import { apiClient, ApiError } from "./api/client";
import type { HealthResponse } from "./api/types";
import { Layout, type NavTab } from "./components/Layout";
import { OverviewPage } from "./pages/OverviewPage";
import { PredictPage } from "./pages/PredictPage";
import { ReplayPage } from "./pages/ReplayPage";
import { SystemPage } from "./pages/SystemPage";

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("overview");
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

  return (
    <Layout
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      health={health}
      healthError={healthError}
      healthChecking={healthChecking}
      onRetryHealth={checkHealth}
    >
      {activeTab === "overview" && (
        <OverviewPage
          health={health}
          healthError={healthError}
          healthChecking={healthChecking}
          onRetryHealth={checkHealth}
        />
      )}
      {activeTab === "replay" && <ReplayPage />}
      {activeTab === "predict" && <PredictPage />}
      {activeTab === "system" && <SystemPage health={health} healthError={healthError} />}
    </Layout>
  );
}

export default App;
