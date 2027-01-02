/**
 * PURPOSE: Shows the replay as moving traffic: dataset, its model, and the answer.
 * HOW:     Every dot is one real record. Its colour is the dataset, and it ends at the answer of the model.
 *          Up to 6 new records per update get a dot, because more would only be a blur.
 */
import { useEffect, useRef, useState } from "react";

import type { PredictionEventItem } from "../../api/types";
import { datasetInfo, type DatasetInfo } from "../../datasets";
import { count } from "../../format";

const DOTS_PER_UPDATE = 6;
const DOTS_KEPT = 36;
const MODEL = { x: 222, y: 100 };
const ANSWERS = { Normal: 56, Attack: 144 };

interface TrafficFlowProps {
  datasets: readonly DatasetInfo[];
  events: PredictionEventItem[];
  active: boolean;
  normal: number;
  attacks: number;
}

interface Dot {
  id: string;
  dataset: string;
  attack: boolean;
  wait: number;
}

/** Picks a few records from the whole list, so that all datasets of this update can appear. */
function pickDots(fresh: PredictionEventItem[]): Dot[] {
  const step = Math.max(1, fresh.length / DOTS_PER_UPDATE);
  const picked: Dot[] = [];
  for (let position = 0; position < fresh.length && picked.length < DOTS_PER_UPDATE; position += step) {
    const event = fresh[Math.floor(position)];
    picked.push({
      id: event.event_id,
      dataset: event.dataset_id,
      attack: event.prediction !== "Normal",
      wait: picked.length * 70,
    });
  }
  return picked;
}

export function TrafficFlow({ datasets, events, active, normal, attacks }: TrafficFlowProps) {
  const [dots, setDots] = useState<Dot[]>([]);
  const newestId = useRef<string | null>(null);

  useEffect(() => {
    const newest = events[0]?.event_id ?? null;
    if (newest === newestId.current) return;
    const known = events.findIndex((event) => event.event_id === newestId.current);
    const fresh = known === -1 ? events : events.slice(0, known);
    newestId.current = newest;
    // An old, finished replay stays still.
    if (active) setDots((previous) => [...previous, ...pickDots(fresh)].slice(-DOTS_KEPT));
  }, [events, active]);

  const rowOf = (id: string) => {
    const index = Math.max(0, datasets.findIndex((dataset) => dataset.id === id));
    return ((index + 0.5) * 200) / datasets.length;
  };

  return (
    <svg
      className="traffic"
      viewBox="0 0 400 200"
      role="img"
      aria-label={`${count(normal)} records answered Normal and ${count(attacks)} answered Attack`}
    >
      {datasets.map(({ id }) => (
        <line key={id} x1="134" y1={rowOf(id)} x2={MODEL.x} y2={MODEL.y} className="scene-line" />
      ))}
      {Object.values(ANSWERS).map((y) => (
        <line key={y} x1={MODEL.x} y1={MODEL.y} x2="306" y2={y} className="scene-line" />
      ))}

      {dots.map((dot) => (
        <circle
          key={dot.id}
          r="3.5"
          className="traffic-dot"
          style={
            {
              fill: datasetInfo(dot.dataset).color,
              animationDelay: `${dot.wait}ms`,
              "--from": `${rowOf(dot.dataset)}px`,
              "--to": `${dot.attack ? ANSWERS.Attack : ANSWERS.Normal}px`,
            } as React.CSSProperties
          }
        />
      ))}

      {datasets.map(({ id, name, color }) => (
        <g key={id} transform={`translate(1 ${rowOf(id) - 15})`}>
          <rect width="133" height="30" rx="5" className="device-body" />
          <rect width="4" height="30" rx="2" style={{ fill: color }} />
          <text x="13" y="19">
            {name}
          </text>
        </g>
      ))}

      <g transform={`translate(${MODEL.x - 32} ${MODEL.y - 26})`} className={active ? "traffic-model working" : "traffic-model"}>
        <rect width="64" height="52" rx="6" className="device-body" />
        <text x="32" y="24" textAnchor="middle">
          {datasets.length > 1 ? "Models" : "Model"}
        </text>
        <text x="32" y="38" textAnchor="middle" className="picture-small">
          LightGBM
        </text>
      </g>

      <Answer y={ANSWERS.Normal} name="Normal" value={normal} />
      <Answer y={ANSWERS.Attack} name="Attack" value={attacks} />
    </svg>
  );
}

function Answer({ y, name, value }: { y: number; name: "Normal" | "Attack"; value: number }) {
  return (
    <g transform={`translate(306 ${y - 24})`} className={`traffic-answer ${name.toLowerCase()}`}>
      <rect width="93" height="48" rx="6" />
      <text x="12" y="20">
        {name}
      </text>
      <text x="12" y="38" className="traffic-count">
        {count(value)}
      </text>
    </g>
  );
}
