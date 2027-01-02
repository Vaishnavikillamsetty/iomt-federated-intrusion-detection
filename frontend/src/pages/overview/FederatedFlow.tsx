/**
 * PURPOSE: The training as a moving picture with four steps: records, protected sums, trees, answer.
 * HOW:     The picture plays the steps one after the other. A click on a step shows only this step, so you
 *          can explain it slowly. The class of the picture (step-1 to step-4) decides what moves.
 * WHY:     The record bars never leave a gateway, because patient data never leaves it.
 */
import { useEffect, useState } from "react";
import { Pause, Play } from "lucide-react";

import { DEVICES } from "../../components/graphics/Devices";
import { motionAllowed } from "../../motion";

const STEPS = [
  ["Three gateways keep their records", "Patient and network data never leave the gateway."],
  ["Each gateway sends protected sums", "Noise and secure aggregation hide what a single record adds."],
  ["The Flower server grows the trees", "It builds one LightGBM model for each dataset."],
  ["The model checks new traffic", "Every record is answered with Normal or Attack."],
] as const;

const STEP_MS = 3200;
const GATEWAYS = [0, 1, 2];
const SERVER_LEFT = [196, 125];

/** A line with one dot that moves along it, either forwards or back. */
function Link({ from, to, className }: { from: number[]; to: number[]; className: string }) {
  const [dx, dy] = [to[0] - from[0], to[1] - from[1]];
  return (
    <g transform={`translate(${from[0]} ${from[1]})`} className={className}>
      <line x2={dx} y2={dy} className="scene-line" />
      <circle
        r="5"
        className="flow-dot"
        style={{ "--dx": `${dx}px`, "--dy": `${dy}px` } as React.CSSProperties}
      />
    </g>
  );
}

export function FederatedFlow() {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(motionAllowed);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => setStep((current) => (current + 1) % STEPS.length), STEP_MS);
    return () => window.clearInterval(timer);
  }, [playing]);

  return (
    <div className="flow">
      <svg
        className={`flow-picture step-${step + 1}`}
        viewBox="0 0 440 250"
        role="img"
        aria-label="Three gateways keep their records and send protected sums to the Flower server. The server grows the trees. The finished model answers Normal or Attack."
      >
        {GATEWAYS.map((i) => (
          <Link key={i} from={[134, 38 + i * 87]} to={SERVER_LEFT} className="flow-training" />
        ))}
        <Link from={[304, 125]} to={[350, 125]} className="flow-answer" />

        {GATEWAYS.map((i) => {
          const Device = DEVICES[i];
          return (
            <g key={i} transform={`translate(2 ${5 + i * 87})`} className="flow-gateway">
              <rect width="132" height="66" rx="6" className="device-body" />
              <text x="10" y="19">
                Gateway {i + 1}
              </text>
              {[42, 54, 34].map((width, row) => (
                <rect key={row} x="10" y={30 + row * 10} width={width} height="5" rx="2.5" className="flow-record" />
              ))}
              <g transform="translate(78 17) scale(0.8)">
                <Device />
              </g>
            </g>
          );
        })}

        <g transform="translate(196 65)" className="flow-server">
          <rect width="108" height="120" rx="6" className="device-body" />
          <text x="54" y="21" textAnchor="middle">
            Flower server
          </text>
          {/* One small tree: first the branches, then the leaves. */}
          <g className="flow-tree">
            <path d="M54 42 32 68M54 42 76 68M32 68 21 96M32 68 43 96M76 68 65 96M76 68 87 96" pathLength={1} />
            <circle cx="54" cy="42" r="6" />
            <circle cx="32" cy="68" r="5" />
            <circle cx="76" cy="68" r="5" />
            {[21, 43, 65, 87].map((x) => (
              <rect key={x} x={x - 6} y="92" width="12" height="9" rx="2.5" />
            ))}
          </g>
        </g>

        <g transform="translate(350 80)">
          <g className="flow-normal">
            <rect width="88" height="40" rx="6" />
            <text x="44" y="25" textAnchor="middle">
              Normal
            </text>
          </g>
          <g className="flow-attack" transform="translate(0 50)">
            <rect width="88" height="40" rx="6" />
            <text x="44" y="25" textAnchor="middle">
              Attack
            </text>
          </g>
        </g>
      </svg>

      <div>
        <ol className="flow-steps">
          {STEPS.map(([title, text], index) => (
            <li key={title}>
              <button
                type="button"
                aria-current={index === step ? "step" : undefined}
                onClick={() => {
                  setStep(index);
                  setPlaying(false);
                }}
              >
                <b>{index + 1}</b>
                <span>
                  <strong>{title}</strong>
                  {text}
                </span>
              </button>
            </li>
          ))}
        </ol>
        <button type="button" className="btn btn-secondary" onClick={() => setPlaying((now) => !now)}>
          {playing ? <Pause size={14} aria-hidden="true" /> : <Play size={14} aria-hidden="true" />}
          {playing ? "Pause" : "Play the steps"}
        </button>
      </div>
    </div>
  );
}
