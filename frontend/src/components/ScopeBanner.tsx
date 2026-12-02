import { Info } from "lucide-react";

interface ScopeBannerProps {
  text?: string;
}

export function ScopeBanner({
  text = "Local Academic Research Demo (Loopback HTTP Only): Traffic replay uses recorded WUSTL-EHMS-2020 CSV files with replay application-clock timestamps, NOT live clinical IoMT traffic. Phase 5 noisy models are excluded; no Differential Privacy guarantee is claimed.",
}: ScopeBannerProps) {
  return (
    <div className="banner banner-info" role="note">
      <Info size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
      <span>{text}</span>
    </div>
  );
}
