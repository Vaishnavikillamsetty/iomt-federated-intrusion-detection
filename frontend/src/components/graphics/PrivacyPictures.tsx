/**
 * PURPOSE: One small moving picture for each of the three protections on the Privacy page.
 * HOW:     Plain SVG. The movement is in styles/graphics.css. The text next to each picture says the same.
 */
import { Lock } from "lucide-react";

const ROWS = [18, 50, 82];

/** Federated learning: the records stay in the box, only a sum (Σ) leaves it. */
export function StayHomePicture() {
  return (
    <svg className="privacy-picture" viewBox="0 0 240 100" aria-hidden="true">
      <path d="M104 50H176" className="scene-line" />
      <rect x="14" y="10" width="90" height="80" rx="6" className="device-body" />
      {[52, 66, 40, 58].map((width, row) => (
        <rect
          key={row}
          x="26"
          y={24 + row * 15}
          width={width}
          height="6"
          rx="3"
          className="record-bar"
          style={{ animationDelay: `${row * 0.15}s` }}
        />
      ))}
      <g className="sum-leaves">
        <circle cx="112" cy="50" r="11" className="sum-token" />
        <text x="112" y="54.5">Σ</text>
      </g>
      <rect x="176" y="28" width="50" height="44" rx="6" className="device-body" />
      <text x="201" y="54">Server</text>
    </svg>
  );
}

/** Secure aggregation: three locked sums become one total. */
export function SecureSumPicture() {
  return (
    <svg className="privacy-picture" viewBox="0 0 240 100" aria-hidden="true">
      {ROWS.map((y) => (
        <path key={y} d={`M40 ${y} L170 50`} className="scene-line" />
      ))}
      {ROWS.map((y, index) => (
        <g
          key={y}
          className="locked-sum"
          style={{ "--dx": "130px", "--dy": `${50 - y}px`, animationDelay: `${index * 0.12}s` } as React.CSSProperties}
        >
          <circle cx="40" cy={y} r="13" className="device-body" />
          <Lock x={33} y={y - 7} width={14} height={14} />
        </g>
      ))}
      <circle cx="188" cy="50" r="26" className="total-ring" />
      <text x="188" y="47">Σ</text>
      <text x="188" y="61" className="picture-small">total</text>
    </svg>
  );
}

/** Differential privacy: random noise moves every value a little. */
export function NoisePicture() {
  return (
    <svg className="privacy-picture" viewBox="0 0 240 100" aria-hidden="true">
      <path d="M20 90H220" className="scene-line" />
      {[34, 56, 44, 68, 50, 30].map((height, index) => (
        <g key={index}>
          <rect x={30 + index * 32} y={90 - height} width="18" height={height} className="true-value" />
          <rect
            x={26 + index * 32}
            y={88 - height}
            width="26"
            height="4"
            rx="2"
            className="noisy-value"
            style={{ animationDelay: `${index * -0.7}s`, animationDirection: index % 2 ? "reverse" : "normal" }}
          />
        </g>
      ))}
    </svg>
  );
}
