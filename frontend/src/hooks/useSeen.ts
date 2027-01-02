/**
 * PURPOSE: Tells a panel when it is on the screen for the first time.
 * WHY:     Bars and lines lower on the page should grow when you scroll to them, not before.
 * HOW:     Until then the panel has the class "waiting", and graphics.css holds its animations.
 */
import { useEffect, useRef, useState } from "react";

export function useSeen<T extends HTMLElement>() {
  const ref = useRef<T | null>(null);
  const [seen, setSeen] = useState(() => typeof IntersectionObserver === "undefined");

  useEffect(() => {
    if (seen || !ref.current) return;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) setSeen(true);
      },
      { rootMargin: "0px 0px -80px 0px" }
    );
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, [seen]);

  return { ref, seen };
}
