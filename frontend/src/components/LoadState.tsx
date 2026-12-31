/**
 * PURPOSE: Shown while a page loads, or when loading failed.
 */
import { ErrorBanner } from "./ErrorBanner";

export function LoadState({ error, onRetry }: { error: string | null; onRetry: () => void }) {
  if (!error) {
    return (
      <div role="status" aria-label="Loading results" style={{ display: "grid", gap: 20 }}>
        <div className="skeleton" style={{ height: 64 }} />
        <div className="skeleton" style={{ height: 320 }} />
        <div className="skeleton" style={{ height: 280 }} />
      </div>
    );
  }
  return (
    <>
      <ErrorBanner title="Results could not be loaded" message={error} />
      <div>
        <button type="button" className="btn btn-primary" onClick={onRetry}>
          Try again
        </button>
      </div>
    </>
  );
}
