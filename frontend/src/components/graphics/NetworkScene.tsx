/**
 * PURPOSE: The picture on the sign-in page: devices send traffic, and the detector stops an attack.
 * HOW:     Grey dots are normal traffic and pass the shield. The red dot is an attack and ends there.
 *          It is only a drawing. It does not show real records.
 */
import { DEVICES } from "./Devices";

const ROWS = [34, 125, 216];
const SHIELD = { x: 300, y: 125 };

function path(y: number): string {
  return `M 78 ${y} C 170 ${y} 190 ${SHIELD.y} ${SHIELD.x - 46} ${SHIELD.y}`;
}

export function NetworkScene() {
  return (
    <svg
      className="scene"
      viewBox="0 0 520 260"
      role="img"
      aria-label="A heart monitor, an infusion drip and a patient watch send traffic. A shield lets normal traffic pass to the hospital and stops an attack."
    >
      {ROWS.map((y) => (
        <path key={y} d={path(y)} className="scene-line" />
      ))}
      <path d={`M ${SHIELD.x + 46} ${SHIELD.y} H 432`} className="scene-line" />

      {ROWS.map((y, index) => (
        <circle
          key={y}
          r="4.5"
          className={index === 1 ? "scene-dot scene-attack" : "scene-dot"}
          style={{ offsetPath: `path("${path(y)}")`, animationDelay: `${index * 1.1}s` }}
        />
      ))}
      {[0, 2.2].map((wait) => (
        <circle
          key={wait}
          r="4.5"
          className="scene-dot scene-pass"
          style={{ offsetPath: `path("M ${SHIELD.x + 46} ${SHIELD.y} H 432")`, animationDelay: `${wait + 1.5}s` }}
        />
      ))}

      {DEVICES.map((Device, index) => (
        <g key={index} transform={`translate(14 ${ROWS[index] - 22})`}>
          <Device />
        </g>
      ))}

      <g transform={`translate(${SHIELD.x} ${SHIELD.y})`}>
        <circle r="46" className="scene-ring" />
        <circle r="46" className="scene-alarm" />
        <path d="M0-30 24-21V2C24 17 14 26 0 32-14 26-24 17-24 2V-21z" className="scene-shield" />
        <path d="M-10 1-3 8 11-7" className="scene-check" />
      </g>

      <g transform="translate(432 89)">
        <rect width="72" height="72" rx="6" className="device-body" />
        <path d="M36 14v20M26 24h20" className="scene-cross" />
        <path d="M14 72V50h12v22M46 72V50h12v22" className="device-line" />
      </g>
    </svg>
  );
}
