/**
 * PURPOSE: Shown when somebody opens a page that their role may not use.
 */
import { useAuth } from "../context/AuthContext";
import { useRouter } from "../context/RouterContext";
import { Panel } from "../components/Panel";
import type { UserRole } from "../api/types";

export function AccessDeniedPage({ allowedRoles }: { allowedRoles?: readonly UserRole[] }) {
  const { role } = useAuth();
  const { navigate } = useRouter();

  return (
    <div role="alert">
      <Panel
        title="You cannot open this page"
        description={
          <>
            You are signed in as {role}.{allowedRoles && ` This page is only for: ${allowedRoles.join(", ")}.`}
          </>
        }
      >
        <div className="btn-row">
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => navigate("/overview", { replace: true })}
          >
            Back to Overview
          </button>
        </div>
      </Panel>
    </div>
  );
}
