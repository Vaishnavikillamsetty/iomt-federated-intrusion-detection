import { useCallback, useEffect, useRef, useState } from "react";

import { apiClient, ApiError } from "../api/client";
import type { PredictionEventItem, ReplayStartRequest, ReplayStatusResponse } from "../api/types";

const POLL_MS = 400;
const EVENTS_SHOWN = 240;

function isActive(status: ReplayStatusResponse | null): boolean {
  return status?.status === "running" || status?.status === "stopping";
}

/**
 * PURPOSE: Status and newest answers of the replay, and the start and stop actions.
 * HOW:     While a replay runs, it asks the backend again 400 ms after each answer.
 */
export function useReplay() {
  const [status, setStatus] = useState<ReplayStatusResponse | null>(null);
  const [events, setEvents] = useState<PredictionEventItem[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const mounted = useRef(true);

  const refresh = useCallback(async (signal?: AbortSignal) => {
    try {
      const [nextStatus, nextEvents] = await Promise.all([
        apiClient.getReplayStatus(signal),
        apiClient.getReplayEvents(EVENTS_SHOWN, signal),
      ]);
      if (signal?.aborted || !mounted.current) return;
      setStatus(nextStatus);
      setEvents(nextEvents.events);
      setError(null);
    } catch (err: unknown) {
      if (signal?.aborted || !mounted.current) return;
      setError(err instanceof ApiError ? err.detailText : "The backend did not answer.");
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    const controller = new AbortController();
    void refresh(controller.signal);
    return () => {
      mounted.current = false;
      controller.abort();
    };
  }, [refresh]);

  const active = isActive(status);
  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    let timer = 0;
    const poll = async () => {
      await refresh(controller.signal);
      if (!controller.signal.aborted) timer = window.setTimeout(poll, POLL_MS);
    };
    timer = window.setTimeout(poll, POLL_MS);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [active, refresh]);

  const run = async (action: () => Promise<ReplayStatusResponse>) => {
    setBusy(true);
    setError(null);
    try {
      const next = await action();
      if (!mounted.current) return;
      setStatus(next);
      await refresh();
    } catch (err: unknown) {
      if (mounted.current) setError(err instanceof ApiError ? err.detailText : "The backend did not answer.");
    } finally {
      if (mounted.current) setBusy(false);
    }
  };

  return {
    status,
    events,
    error,
    busy,
    active,
    start: (request: ReplayStartRequest) => run(() => apiClient.startReplay(request)),
    stop: () => run(() => apiClient.stopReplay()),
  };
}
