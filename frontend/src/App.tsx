import { useEffect, useState } from "react";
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

  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .getHealth(controller.signal)
      .then((res) => {
        setHealth(res);
        setHealthError(null);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setHealthError(err instanceof ApiError ? err.detailText : "Backend unreachable.");
      });
    return () => controller.abort();
  }, []);

  return (
    <Layout
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      health={health}
      healthError={healthError}
    >
      {activeTab === "overview" && <OverviewPage />}
      {activeTab === "replay" && <ReplayPage />}
      {activeTab === "predict" && <PredictPage />}
      {activeTab === "system" && <SystemPage />}
    </Layout>
  );
}

export default App;
