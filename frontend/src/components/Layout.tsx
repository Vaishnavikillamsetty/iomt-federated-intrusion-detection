import { useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  ChevronRight,
  Cpu,
  FlaskConical,
  Home,
  Lock,
  LogOut,
  Menu,
  Radio,
  ShieldCheck,
  X,
} from "lucide-react";
import type { HealthResponse, UserRole } from "../api/types";
import { useAuth } from "../context/AuthContext";
import { useRouter } from "../context/RouterContext";
import { DATASETS } from "../content/projectInfo";

export interface NavItemConfig {
  id: "overview" | "replay" | "predict" | "privacy" | "results" | "system";
  path: "/overview" | "/replay" | "/predict" | "/privacy" | "/results" | "/system";
  label: string;
  roles: ReadonlyArray<UserRole>;
  icon: React.ReactNode;
}

export const NAV_ITEMS: ReadonlyArray<NavItemConfig> = [
  {
    id: "overview",
    path: "/overview",
    label: "Project Overview",
    roles: ["admin", "analyst", "viewer"],
    icon: <Home size={16} aria-hidden="true" />,
  },
  {
    id: "replay",
    path: "/replay",
    label: "Live Traffic Monitor",
    roles: ["admin", "analyst", "viewer"],
    icon: <Radio size={16} aria-hidden="true" />,
  },
  {
    id: "predict",
    path: "/predict",
    label: "Test a Record",
    roles: ["admin", "analyst"],
    icon: <FlaskConical size={16} aria-hidden="true" />,
  },
  {
    id: "privacy",
    path: "/privacy",
    label: "Training & Privacy",
    roles: ["admin", "analyst", "viewer"],
    icon: <Lock size={16} aria-hidden="true" />,
  },
  {
    id: "results",
    path: "/results",
    label: "Detailed Results",
    roles: ["admin", "analyst", "viewer"],
    icon: <BarChart3 size={16} aria-hidden="true" />,
  },
  {
    id: "system",
    path: "/system",
    label: "System Health",
    roles: ["admin"],
    icon: <Cpu size={16} aria-hidden="true" />,
  },
];

const ROLE_HELP: Record<UserRole, string> = {
  admin: "Admin: can see every page and start or stop the live traffic monitor.",
  analyst: "Analyst: can see results and test records, but cannot start the live monitor.",
  viewer: "Viewer: read-only access to results.",
};

/** The three datasets this project uses, shown at the top of every page. */
function DatasetStrip() {
  return (
    <div className="dataset-strip" aria-label="Datasets used in this project">
      <span className="dataset-strip-label">Datasets:</span>
      {DATASETS.map((d) => (
        <span
          key={d.id}
          className={`dataset-chip ${d.role === "Main dataset" ? "main" : ""}`}
          title={`${d.fullName}. ${d.role}.`}
        >
          {d.name}
          {d.role === "Main dataset" ? " (main)" : ""}
        </span>
      ))}
    </div>
  );
}

const ROLE_BADGE_CLASS: Record<UserRole, string> = {
  admin: "badge-info",
  analyst: "badge-warn",
  viewer: "badge-neutral",
};

interface LayoutProps {
  health: HealthResponse | null;
  healthError: string | null;
  healthChecking?: boolean;
  onRetryHealth?: () => void;
  pageTitle?: string;
  children: React.ReactNode;
}

export function Layout({
  health,
  healthError,
  healthChecking = false,
  onRetryHealth,
  pageTitle,
  children,
}: LayoutProps) {
  const { user, role, logout } = useAuth();
  const { pathname, navigate } = useRouter();
  const [drawerOpen, setDrawerOpen] = useState(false);
  const menuBtnRef = useRef<HTMLButtonElement | null>(null);

  const visibleNavItems = NAV_ITEMS.filter((item) => (role ? item.roles.includes(role) : false));
  const currentNav = NAV_ITEMS.find((item) => item.path === pathname);
  const resolvedTitle = pageTitle ?? currentNav?.label ?? "Access Control";

  useEffect(() => {
    if (!drawerOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setDrawerOpen(false);
        menuBtnRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [drawerOpen]);

  const handleSelect = (targetPath: string) => {
    navigate(targetPath);
    setDrawerOpen(false);
  };

  return (
    <div className="app-shell">
      {drawerOpen && (
        <button
          type="button"
          className="drawer-backdrop"
          aria-label="Close navigation backdrop"
          onClick={() => {
            setDrawerOpen(false);
            menuBtnRef.current?.focus();
          }}
        />
      )}

      <nav
        className={`sidebar ${drawerOpen ? "open" : ""}`}
        aria-label="Main navigation"
      >
        <div className="brand-block">
          <div>
            <p className="brand-title">
              <ShieldCheck size={18} className="brand-accent" aria-hidden="true" />
              <span>IoMT Intrusion Detection</span>
            </p>
            <p className="brand-subtitle">Federated LightGBM + Flower</p>
            <p className="brand-subtitle" style={{ fontSize: 11 }}>
              IoMT = Internet of Medical Things
            </p>
          </div>
          {drawerOpen && (
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => {
                setDrawerOpen(false);
                menuBtnRef.current?.focus();
              }}
              aria-label="Close navigation menu"
            >
              <X size={16} aria-hidden="true" />
            </button>
          )}
        </div>

        <div>
          <p className="nav-section-label">Pages</p>
          <ul className="nav-list">
            {visibleNavItems.map((item) => (
              <li key={item.id}>
                <button
                  type="button"
                  className="nav-btn"
                  aria-current={pathname === item.path ? "page" : undefined}
                  onClick={() => handleSelect(item.path)}
                >
                  {item.icon}
                  <span>{item.label}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>

        <div className="sidebar-footer">
          <p className="kpi-label">Backend connection</p>
          {healthError ? (
            <>
              <span className="badge badge-attack" title={healthError}>
                Backend offline
              </span>
              {onRetryHealth && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ padding: "4px 8px", fontSize: 11.5 }}
                  disabled={healthChecking}
                  onClick={onRetryHealth}
                >
                  {healthChecking ? "Retrying..." : "Try again"}
                </button>
              )}
            </>
          ) : health?.models_loaded ? (
            <span className="badge badge-normal">
              <Activity size={12} aria-hidden="true" />
              Connected ({health.loaded_models.length} models loaded)
            </span>
          ) : (
            <span className="badge badge-warn">Connecting...</span>
          )}
          <p className="muted-text" style={{ fontSize: 11.5 }}>
            The backend (FastAPI) loads the trained models and answers this website.
          </p>
        </div>
      </nav>

      <div className="main-column">
        <header className="topbar">
          <div className="topbar-left">
            <button
              ref={menuBtnRef}
              type="button"
              className="mobile-menu-btn"
              onClick={() => setDrawerOpen((prev) => !prev)}
              aria-label="Open navigation menu"
              aria-expanded={drawerOpen}
            >
              <Menu size={18} aria-hidden="true" />
            </button>
            <div className="breadcrumb" aria-label="Breadcrumb">
              <span style={{ fontSize: 12.5 }}>IoMT Intrusion Detection System (IDS)</span>
              <ChevronRight size={14} aria-hidden="true" />
              <h1 className="page-title">{resolvedTitle}</h1>
            </div>
          </div>

          <div className="topbar-right">
            <DatasetStrip />
            {user && (
              <span className="muted-text mono" style={{ color: "var(--color-text-primary)" }}>
                {user.name}
              </span>
            )}
            {role && (
              <span className={`badge ${ROLE_BADGE_CLASS[role]} mono`} title={ROLE_HELP[role]}>
                {role.toUpperCase()}
              </span>
            )}
            <button
              type="button"
              className="btn btn-secondary"
              style={{ minHeight: 28, padding: "3px 10px", fontSize: 12 }}
              onClick={() => logout()}
            >
              <LogOut size={13} aria-hidden="true" />
              <span>Logout</span>
            </button>
          </div>
        </header>

        <main className="content-area">{children}</main>
      </div>
    </div>
  );
}
