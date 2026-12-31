/**
 * PURPOSE: The red box for an error message.
 */
import { AlertCircle } from "lucide-react";

interface ErrorBannerProps {
  title?: string;
  message: string;
}

export function ErrorBanner({ title = "Request Error", message }: ErrorBannerProps) {
  return (
    <div className="banner banner-error" role="alert">
      <AlertCircle size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
      <div>
        <strong>{title}: </strong>
        <span>{message}</span>
      </div>
    </div>
  );
}
