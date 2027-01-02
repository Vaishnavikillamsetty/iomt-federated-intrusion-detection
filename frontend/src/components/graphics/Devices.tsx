/**
 * PURPOSE: Small drawings of medical devices, used in the pictures of the system.
 * HOW:     Each one is about 56 x 44 and is placed with a <g transform> around it.
 */
export function HeartMonitor() {
  return (
    <g className="device">
      <rect width="56" height="38" rx="5" className="device-body" />
      <path d="M20 44h16M28 38v6" className="device-line" />
      <path d="M6 21h10l4-9 6 17 5-11 3 3h16" className="device-pulse" pathLength={1} />
    </g>
  );
}

export function InfusionDrip() {
  return (
    <g className="device">
      <path d="M17 2h22v13q0 7-11 9-11-2-11-9z" className="device-body" />
      <path d="M17 11h22M28 24v16q0 4 5 4h12" className="device-line" />
      <circle cx="28" cy="27" r="2.5" className="device-drop" />
    </g>
  );
}

export function PatientWatch() {
  return (
    <g className="device">
      <path d="M20 10V1h16v9M20 34v9h16v-9" className="device-line" />
      <rect x="14" y="9" width="28" height="26" rx="7" className="device-body" />
      <path d="M28 28l-6.5-6.5a3.6 3.6 0 0 1 6.5-4 3.6 3.6 0 0 1 6.5 4z" className="device-heart" />
    </g>
  );
}

export const DEVICES = [HeartMonitor, InfusionDrip, PatientWatch];
