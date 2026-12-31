/**
 * PURPOSE: Loads the scores of all three datasets, for Overview and Privacy.
 * HOW:     If the page is closed before the answer is here, the request is stopped (AbortController).
 */
import { useCallback, useEffect, useRef, useState } from "react";

import { apiClient, ApiError } from "../api/client";
import type { DashboardResponse } from "../api/types";

export function useDashboard() {
  const [data, setData] = useState<DashboardResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const request = useRef<AbortController | null>(null);

  const load = useCallback(() => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setError(null);
    apiClient
      .getDashboard(controller.signal)
      .then((response) => {
        if (!controller.signal.aborted) setData(response);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setError(err instanceof ApiError ? err.detailText : "The backend did not answer.");
      });
  }, []);

  useEffect(() => {
    load();
    return () => request.current?.abort();
  }, [load]);

  return { data, error, reload: load };
}
