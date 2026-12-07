import { Info } from "lucide-react";

interface ScopeBannerProps {
  text?: string;
}

export function ScopeBanner({
  text = "Local Academic Research Demo (Loopback HTTP Only): Recorded WUSTL-EHMS-2020 CSV replay with application-clock timestamps; Phase 5 noisy DP models are excluded.",
}: ScopeBannerProps) {
  return (
    <div className="scope-strip" role="note">
      <Info size={15} className="brand-accent" aria-hidden="true" style={{ flexShrink: 0 }} />
      <span>{text}</span>
    </div>
  );
}
