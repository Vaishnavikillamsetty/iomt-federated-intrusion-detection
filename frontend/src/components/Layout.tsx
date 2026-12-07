import { useState } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  FlaskConical,
  Menu,
  Radio,
  ShieldCheck,
  X,
} from "lucide-react";
import type { HealthResponse } from "../api/types";

export type NavTab = "overview" | "replay" | "predict" | "system";

interface LayoutProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  health: HealthResponse | null;
  healthError: string | null;
  healthChecking?: boolean;
  onRetryHealth?: () => void;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: React.ReactNode }> = [
  { id: "overview", label: "Overview", icon: <BarChart3 size={18} aria-hidden="true" /> },
  { id: "replay", label: "Recorded Traffic Replay", icon: <Radio size={18} aria-hidden="true" /> },
  { id: "predict", label: "Prediction Lab", icon: <FlaskConical size={18} aria-hidden="true" /> },
  { id: "system", label: "System Monitoring", icon: <Cpu size={18} aria-hidden="true" /> },
];

export function Layout({
  activeTab,
  onSelectTab,
  health,
  healthError,
  healthChecking = false,
  onRetryHealth,
  children,
}: LayoutProps) {
  const [drawerOpen, setDrawerOpen] = useState(false);

  const handleSelect = (tab: NavTab) => {
    onSelectTab(tab);
    setDrawerOpen(false);
  };

  return (
    <div className="app-shell">
      <nav
        className={`sidebar ${drawerOpen ? "open" : ""}`}
        aria-label="Primary SOC navigation"
      >
        <div className="brand-block">
          <div>
            <p className="brand-title">
              <ShieldCheck size={20} className="brand-accent" aria-hidden="true" />
              <span>IoMT SOC Monitor</span>
            </p>
            <p className="brand-subtitle">Federated LightGBM + Flower</p>
          </div>
          {drawerOpen && (
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setDrawerOpen(false)}
              aria-label="Close navigation menu"
            >
              <X size={18} aria-hidden="true" />
            </button>
          )}
        </div>

        <div>
          <p className="nav-section-label">Operations</p>
          <ul className="nav-list">
            {NAV_ITEMS.map((item) => (
              <li key={item.id}>
                <button
                  type="button"
                  className="nav-btn"
                  aria-current={activeTab === item.id ? "page" : undefined}
                  onClick={() => handleSelect(item.id)}
                >
                  {item.icon}
                  <span>{item.label}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>

        <div className="sidebar-footer">
          <p className="kpi-label">API Telemetry Link</p>
          {healthError ? (
            <>
              <span className="badge badge-attack" title={healthError}>
                Offline / Unreachable
              </span>
              {onRetryHealth && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ marginTop: 6, padding: "4px 10px", fontSize: 12 }}
                  disabled={healthChecking}
                  onClick={onRetryHealth}
                >
                  {healthChecking ? "Retrying..." : "Retry Health Check"}
                </button>
              )}
            </>
          ) : health?.models_loaded ? (
            <span className="badge badge-normal">
              <Activity size={12} aria-hidden="true" />
              Connected ({health.loaded_models.length} models)
            </span>
          ) : (
            <span className="badge badge-warn">Connecting...</span>
          )}
          <p className="muted-text" style={{ fontSize: 11 }}>
            Loopback HTTP Demo Only
          </p>
        </div>
      </nav>

      <div className="main-column">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setDrawerOpen((prev) => !prev)}
              aria-label="Open navigation menu"
              aria-expanded={drawerOpen}
            >
              <Menu size={20} aria-hidden="true" />
            </button>
            <h1 className="page-title">
              {NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? "IoMT SOC Monitor"}
            </h1>
          </div>

          <div className="btn-row">
            <span className="badge badge-neutral">WUSTL-EHMS-2020</span>
            <span className="badge badge-info">Non-DP Authoritative Models</span>
          </div>
        </header>

        <main className="content-area">{children}</main>
      </div>
    </div>
  );
}
