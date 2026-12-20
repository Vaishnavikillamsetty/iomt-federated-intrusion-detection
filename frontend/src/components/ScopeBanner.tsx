import { Info } from "lucide-react";

interface ScopeBannerProps {
  text?: string;
}

export function ScopeBanner({
  text = "Local Academic Research Demo (Loopback HTTP Only): Recorded WUSTL-EHMS-2020 CSV replay with application-clock timestamps; legacy Phase 5 post-hoc leaf-noise models are excluded (SecAgg + RDP-DP histogram results are on the Privacy page).",
}: ScopeBannerProps) {
  return (
    <div className="scope-strip" role="note">
      <Info size={15} className="brand-accent" aria-hidden="true" style={{ flexShrink: 0 }} />
      <span>{text}</span>
    </div>
  );
}
