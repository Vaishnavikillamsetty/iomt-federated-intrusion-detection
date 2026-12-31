/**
 * PURPOSE: The frame around every page: menu on the left, title and logout at the top.
 * HOW:     NAV_ITEMS lists the pages and the roles that may see them. On a phone the menu is a drawer.
 */
import { useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  FlaskConical,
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
import { DATASETS } from "../datasets";
import { DatasetTag } from "./DatasetTag";

export interface NavItemConfig {
  id: "overview" | "replay" | "predict" | "privacy" | "system";
  path: "/overview" | "/replay" | "/predict" | "/privacy" | "/system";
  label: string;
  roles: ReadonlyArray<UserRole>;
  icon: React.ReactNode;
}

export const NAV_ITEMS: ReadonlyArray<NavItemConfig> = [
  {
    id: "overview",
    path: "/overview",
    label: "Overview",
    roles: ["admin", "analyst", "viewer"],
    icon: <BarChart3 size={16} aria-hidden="true" />,
  },
  {
    id: "replay",
    path: "/replay",
    label: "Recorded Traffic Replay",
    roles: ["admin", "analyst", "viewer"],
    icon: <Radio size={16} aria-hidden="true" />,
  },
  {
    id: "predict",
    path: "/predict",
    label: "Prediction Lab",
    roles: ["admin", "analyst"],
    icon: <FlaskConical size={16} aria-hidden="true" />,
  },
  {
    id: "privacy",
    path: "/privacy",
    label: "Privacy",
    roles: ["admin", "analyst", "viewer"],
    icon: <Lock size={16} aria-hidden="true" />,
  },
  {
    id: "system",
    path: "/system",
    label: "System Monitoring",
    roles: ["admin"],
    icon: <Cpu size={16} aria-hidden="true" />,
  },
];

const ROLE_BADGE_CLASS: Record<UserRole, string> = {
  admin: "badge-info",
  analyst: "badge-warn",
  viewer: "badge-neutral",
};

const ROLE_NAMES: Record<UserRole, string> = { admin: "Admin", analyst: "Analyst", viewer: "Viewer" };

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
              <span>IoMT Monitor</span>
            </p>
            <p className="brand-subtitle">Internet of Medical Things: intrusion detection</p>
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
          <p className="kpi-label">Backend</p>
          {healthError ? (
            <>
              <span className="badge badge-attack" title={healthError}>
                Not connected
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
              Connected
            </span>
          ) : (
            <span className="badge badge-warn">Connecting...</span>
          )}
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
            <h1 className="page-title">{resolvedTitle}</h1>
          </div>

          <div className="topbar-right">
            <div className="topbar-datasets" aria-label="Datasets used">
              {DATASETS.map(({ id }) => (
                <DatasetTag key={id} id={id} />
              ))}
            </div>
            {user && (
              <span className="muted-text">
                {user.name}
              </span>
            )}
            {role && (
              <span className={`badge ${ROLE_BADGE_CLASS[role]}`}>{ROLE_NAMES[role]}</span>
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
