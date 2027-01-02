/**
 * PURPOSE: Says whether the page may move.
 * WHY:     Some people switch animations off in their system, because movement makes them dizzy.
 */
export function motionAllowed(): boolean {
  return (
    typeof window.matchMedia === "function" &&
    !window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}
