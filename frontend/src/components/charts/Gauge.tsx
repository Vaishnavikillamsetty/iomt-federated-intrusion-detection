/**
 * PURPOSE: The attack probability as a dial: left is 0%, right is 100%.
 * HOW:     The arc is half a circle. Its first dash is as long as the value, and the needle turns with it.
 *          With limit, a mark shows the 50% where the answer changes from Normal to Attack.
 */
import { percent } from "../../format";
import { useCountUp } from "../../hooks/useCountUp";

const ARC = "M 20 100 A 80 80 0 0 1 180 100";
const LENGTH = Math.PI * 80;

interface GaugeProps {
  /** null means there is no answer yet. */
  value: number | null;
  color: string;
  busy?: boolean;
  limit?: boolean;
}

export function Gauge({ value, color, busy = false, limit = false }: GaugeProps) {
  const shown = useCountUp(value ?? 0);
  const label = value === null ? "No attack probability yet" : `Attack probability: ${percent(value)}`;

  return (
    <svg className={busy ? "gauge gauge-busy" : "gauge"} viewBox="0 0 200 148" role="img" aria-label={label}>
      <path d={ARC} className="gauge-track" />
      {shown > 0 && <path d={ARC} style={{ stroke: color }} strokeDasharray={`${shown * LENGTH} ${LENGTH * 2}`} />}
      {limit && (
        <>
          <line x1="100" y1="9" x2="100" y2="31" className="gauge-limit" />
          <text x="100" y="46" className="gauge-small">
            50%
          </text>
        </>
      )}
      {/* Two groups, because the busy animation would replace the turn of the needle. */}
      <g transform={`rotate(${shown * 180 - 90} 100 100)`}>
        <g className="gauge-needle">
          <line x1="100" y1="100" x2="100" y2="52" />
          <circle cx="100" cy="100" r="6" />
        </g>
      </g>
      {value !== null && (
        <text x="100" y="127" className="gauge-value">
          {percent(shown)}
        </text>
      )}
      <text x="100" y="143" className="gauge-small">
        Attack probability
      </text>
    </svg>
  );
}
