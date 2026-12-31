/**
 * PURPOSE: One dot for every checked record of the replay: how sure is the model that it is an attack?
 * HOW:     Above the dashed 50% line the answer is Attack.
 */
import { useWidth } from "../../hooks/useWidth";
import type { PredictionEventItem } from "../../api/types";
import { datasetInfo } from "../../datasets";
import { percent } from "../../format";

const HEIGHT = 240;
const MARGIN = { top: 12, right: 12, bottom: 28, left: 44 };

export function ProbabilityTimeline({ events }: { events: PredictionEventItem[] }) {
  const { ref, width } = useWidth<HTMLDivElement>();
  const plotWidth = width - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const y = (value: number) => MARGIN.top + (1 - value) * plotHeight;
  const first = events[0]?.record_index ?? 0;
  const span = Math.max(1, (events[events.length - 1]?.record_index ?? 1) - first);

  return (
    <div className="line-plot" ref={ref}>
      <svg width={width} height={HEIGHT} role="img" aria-label="Attack probability of the newest records">
        {[0, 0.5, 1].map((tick) => (
          <g key={tick}>
            <line
              className={tick === 0.5 ? "limit-line" : "grid-line"}
              x1={MARGIN.left}
              x2={width - MARGIN.right}
              y1={y(tick)}
              y2={y(tick)}
            />
            <text className="axis-text" x={MARGIN.left - 10} y={y(tick) + 4} textAnchor="end">
              {tick * 100}%
            </text>
          </g>
        ))}
        {events.map((event) => (
          <circle
            key={event.event_id}
            className="timeline-dot"
            cx={MARGIN.left + 6 + ((event.record_index - first) / span) * (plotWidth - 12)}
            cy={y(event.attack_probability)}
            r={4}
            style={{ fill: datasetInfo(event.dataset_id).color }}
          >
            <title>
              {`${datasetInfo(event.dataset_id).name}, record ${event.record_index + 1}: ${event.prediction}, ${percent(event.attack_probability)}`}
            </title>
          </circle>
        ))}
        {events.length > 0 && (
          <>
            <text className="axis-text" x={MARGIN.left} y={HEIGHT - 6}>
              Record {first + 1}
            </text>
            <text className="axis-text" x={width - MARGIN.right} y={HEIGHT - 6} textAnchor="end">
              Record {first + span + 1}
            </text>
          </>
        )}
      </svg>
    </div>
  );
}
