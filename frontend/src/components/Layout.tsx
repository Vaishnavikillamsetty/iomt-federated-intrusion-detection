import { useState } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  Menu,
  PlayCircle,
  SearchCheck,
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
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: React.ReactNode }> = [
  { id: "overview", label: "Overview & Metrics", icon: <BarChart3 size={18} aria-hidden="true" /> },
  { id: "replay", label: "Recorded Traffic Replay", icon: <PlayCircle size={18} aria-hidden="true" /> },
  { id: "predict", label: "Prediction Inspector", icon: <SearchCheck size={18} aria-hidden="true" /> },
  { id: "system", label: "Host System & Scope", icon: <Cpu size={18} aria-hidden="true" /> },
];

export function Layout({
  activeTab,
  onSelectTab,
  health,
  healthError,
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
        aria-label="Primary dashboard navigation"
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
          <div>
            <p className="brand-title">
              <ShieldCheck size={20} aria-hidden="true" />
              <span>IoMT Federated IDS</span>
            </p>
            <p className="brand-subtitle">LightGBM + Flower Monitoring</p>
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

        <div style={{ marginTop: "auto", paddingTop: 12, borderTop: "1px solid #e2e8f0" }}>
          <p className="muted-text" style={{ fontWeight: 600, marginBottom: 4 }}>
            Backend Status
          </p>
          {healthError ? (
            <span className="badge badge-attack">Offline / Error</span>
          ) : health?.models_loaded ? (
            <span className="badge badge-normal">
              <Activity size={12} aria-hidden="true" />
              Healthy ({health.loaded_models.length} models)
            </span>
          ) : (
            <span className="badge badge-warn">Checking...</span>
          )}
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
            <div>
              <h1 className="page-title">
                {NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? "IoMT IDS Dashboard"}
              </h1>
            </div>
          </div>

          <div className="btn-row">
            <span className="badge badge-neutral">Local Academic Demo (Loopback HTTP)</span>
            <span className="badge badge-info">WUSTL-EHMS-2020</span>
          </div>
        </header>

        <main className="content-area">{children}</main>
      </div>
    </div>
  );
}
