import { percent } from "../../format";
import { useCountUp } from "../../hooks/useCountUp";

const RADIUS = 38;
const LENGTH = 2 * Math.PI * RADIUS;

/** One score between 0% and 100% as a ring that fills up. */
export function ScoreRing({ value, color, label }: { value: number; color: string; label: string }) {
  const shown = useCountUp(value);
  return (
    <svg className="score-ring" viewBox="0 0 92 92" role="img" aria-label={`${label}: ${percent(value)}`}>
      <circle cx="46" cy="46" r={RADIUS} className="score-ring-track" />
      <circle
        cx="46"
        cy="46"
        r={RADIUS}
        style={{ stroke: color }}
        strokeDasharray={`${shown * LENGTH} ${LENGTH}`}
        transform="rotate(-90 46 46)"
      />
      <text x="46" y="51" textAnchor="middle">
        {percent(shown)}
      </text>
    </svg>
  );
}
