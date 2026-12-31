/**
 * PURPOSE: Horizontal bars with the label on the left and the number on the right.
 * WHY:     The charts are plain HTML and SVG, so the website needs no chart library.
 */
export interface BarItem {
  label: string;
  value: number;
  text: string;
  /** Extra information, shown under the label. */
  detail?: string;
  color?: string;
}

interface BarListProps {
  label: string;
  items: BarItem[];
  /** The value of a full bar. The largest value is used if it is not given. */
  max?: number;
  /** Two bars next to each other, for a list that fills the whole width. */
  wide?: boolean;
}

export function BarList({ label, items, max, wide = false }: BarListProps) {
  const full = max ?? Math.max(...items.map((item) => item.value), Number.EPSILON);
  return (
    <ul className={wide ? "bar-list wide" : "bar-list"} aria-label={label}>
      {items.map((item, index) => (
        <li key={item.label} title={item.detail ? `${item.label}: ${item.text}, ${item.detail}` : undefined}>
          <span className="bar-label">
            {item.label}
            {item.detail && <small>{item.detail}</small>}
          </span>
          <span className="bar-track" aria-hidden="true">
            <span
              className="bar-fill"
              style={{
                width: `${Math.min(1, item.value / full) * 100}%`,
                background: item.color ?? "var(--data-neutral)",
                animationDelay: `${Math.min(index, 10) * 35}ms`,
              }}
            />
          </span>
          <span className="bar-value">{item.text}</span>
        </li>
      ))}
    </ul>
  );
}
