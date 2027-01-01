/**
 * PURPOSE: A picture of the training: three gateways, the server, and the finished model's answer.
 * HOW:     Blue dots are the protected sums going to the server. Grey dots are the trees coming back.
 *          The white dot is the finished model giving its answer.
 * WHY:     The record bars stay inside each gateway, because patient data never leaves it.
 */
const GATEWAYS = [0, 1, 2];
const SERVER = { x: 168, y: 110 };

/** A line from one point to another, with dots that move along it. */
function Link({ from, to, delay, training }: { from: number[]; to: number[]; delay: number; training?: boolean }) {
  const [dx, dy] = [to[0] - from[0], to[1] - from[1]];
  const length = Math.hypot(dx, dy);
  const angle = (Math.atan2(dy, dx) * 180) / Math.PI;
  const dot = (name: string, wait: number) => (
    <circle
      r="3.5"
      className={`flow-dot ${name}`}
      style={{ "--length": `${length}px`, animationDelay: `${wait}s` } as React.CSSProperties}
    />
  );
  return (
    <g transform={`translate(${from[0]} ${from[1]}) rotate(${angle})`}>
      <line x2={length} className="flow-line" />
      {dot(training ? "flow-sums" : "flow-answer", delay)}
      {training && dot("flow-return", delay + 2)}
    </g>
  );
}

export function FederatedFlow() {
  return (
    <figure className="flow">
      <svg
        viewBox="0 0 400 220"
        role="img"
        aria-label="Three gateways keep their records and send protected sums to the Flower server. The server sends trees back. The finished model answers Normal or Attack."
      >
        {GATEWAYS.map((i) => (
          <Link key={i} from={[98, 34 + i * 76]} to={[SERVER.x, SERVER.y]} delay={i * 0.25} training />
        ))}
        <Link from={[264, SERVER.y]} to={[312, SERVER.y]} delay={3} />

        {GATEWAYS.map((i) => (
          <g key={i} transform={`translate(1 ${6 + i * 76})`}>
            <rect width="97" height="56" rx="6" className="flow-box" />
            <text x="10" y="21">
              Gateway {i + 1}
            </text>
            {[46, 62, 34].map((width, row) => (
              <rect key={row} x="10" y={30 + row * 7} width={width} height="3" rx="1.5" className="flow-record" />
            ))}
          </g>
        ))}

        <g transform="translate(168 78)">
          <rect width="96" height="64" rx="6" className="flow-box flow-server" />
          <text x="48" y="28" textAnchor="middle">
            Flower server
          </text>
          <text x="48" y="46" textAnchor="middle" className="flow-small">
            grows the trees
          </text>
        </g>

        <g transform="translate(312 78)">
          <rect width="87" height="64" rx="6" className="flow-box" />
          <text x="43.5" y="28" textAnchor="middle" className="flow-normal">
            Normal
          </text>
          <text x="43.5" y="46" textAnchor="middle" className="flow-attack">
            or Attack
          </text>
        </g>
      </svg>
      <figcaption>
        <span>
          <i className="flow-key" /> Protected sums
        </span>
        <span>
          <i className="flow-key flow-key-return" /> Trees sent back
        </span>
        <span>
          <i className="flow-key flow-key-record" /> Records stay here
        </span>
      </figcaption>
    </figure>
  );
}
