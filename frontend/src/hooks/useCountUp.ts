/**
 * PURPOSE: Counts from the shown number to the new one (first from 0), for score rings and dials.
 * WHY:     People who turned animations off in their system see the number at once.
 */
import { useEffect, useRef, useState } from "react";

import { motionAllowed } from "../motion";

const DURATION_MS = 700;

export function useCountUp(target: number): number {
  const [value, setValue] = useState(() => (motionAllowed() ? 0 : target));

  const latest = useRef(value);
  latest.current = value;

  useEffect(() => {
    if (!motionAllowed()) {
      setValue(target);
      return;
    }
    let frame = 0;
    const from = latest.current;
    const start = performance.now();
    const step = (now: number) => {
      const progress = Math.min(1, Math.max(0, now - start) / DURATION_MS);
      setValue(from + (target - from) * (1 - (1 - progress) ** 3));
      if (progress < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [target]);

  return value;
}
