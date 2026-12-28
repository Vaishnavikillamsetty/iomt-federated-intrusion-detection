import { useEffect, useState } from "react";

const DURATION_MS = 700;

function motionAllowed(): boolean {
  return (
    typeof window.matchMedia === "function" &&
    !window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

/** Counts from 0 to the target once. People who turned animations off see the number at once. */
export function useCountUp(target: number): number {
  const [value, setValue] = useState(() => (motionAllowed() ? 0 : target));

  useEffect(() => {
    if (!motionAllowed()) {
      setValue(target);
      return;
    }
    let frame = 0;
    const start = performance.now();
    const step = (now: number) => {
      const progress = Math.min(1, Math.max(0, now - start) / DURATION_MS);
      setValue(target * (1 - (1 - progress) ** 3));
      if (progress < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [target]);

  return value;
}
