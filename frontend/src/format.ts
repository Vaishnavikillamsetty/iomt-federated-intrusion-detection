export function percent(value: number | null | undefined, digits = 1): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "N/A";
  const text = (value * 100).toFixed(digits);
  // 99.96% must not be shown as "100.0%", because some records were missed.
  if (value < 1 && Number(text) === 100) return `${(100 - 10 ** -digits).toFixed(digits)}%`;
  return `${text}%`;
}

export function count(value: number | null | undefined): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toLocaleString("en-US") : "N/A";
}

export function compact(value: number): string {
  return value < 10_000
    ? count(value)
    : new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(value);
}

export function fileSize(kilobytes: number): string {
  return kilobytes < 1000 ? `${kilobytes.toFixed(0)} KB` : `${(kilobytes / 1024).toFixed(1)} MB`;
}

export function epsilonLabel(epsilon: string): string {
  return epsilon === "inf" ? "No noise" : `ε = ${epsilon}`;
}
