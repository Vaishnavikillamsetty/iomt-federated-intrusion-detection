import { ShieldAlert } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useRouter } from "../context/RouterContext";

interface AccessDeniedPageProps {
  attemptedPath: string;
  requiredRolesLabel?: string;
}

export function AccessDeniedPage({
  attemptedPath,
  requiredRolesLabel,
}: AccessDeniedPageProps) {
  const { user } = useAuth();
  const { navigate } = useRouter();

  return (
    <section className="card" role="alert" aria-label="Access Denied" style={{ maxWidth: 640 }}>
      <div className="card-header-row">
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <ShieldAlert size={20} style={{ color: "var(--color-danger)" }} aria-hidden="true" />
          <h2 style={{ margin: 0, fontSize: 16, fontWeight: 700 }}>403 — Access Denied</h2>
        </div>
        <span className="badge badge-attack mono">ROLE: {user?.role?.toUpperCase() ?? "UNKNOWN"}</span>
      </div>
      <p className="muted-text" style={{ fontSize: 13, color: "var(--color-text-primary)" }}>
        Your current role (<span className="mono">{user?.role ?? "unassigned"}</span>) is not
        authorized to access <span className="mono">{attemptedPath}</span>.
      </p>
      {requiredRolesLabel && (
        <p className="muted-text">
          Required permission scope: <span className="mono">{requiredRolesLabel}</span>. FastAPI
          backend endpoints enforce identical RBAC checks independently of the UI.
        </p>
      )}
      <div className="btn-row">
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => navigate("/overview", { replace: true })}
        >
          Return to Overview
        </button>
        <button
          type="button"
          className="btn btn-secondary"
          onClick={() => navigate("/replay", { replace: true })}
        >
          Go to Recorded Traffic Replay
        </button>
      </div>
    </section>
  );
}
