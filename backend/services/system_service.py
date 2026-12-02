"""
Host / Application-Machine System Monitoring Service (Phase 6, Step 2).
Uses psutil to report CPU, RAM, and backend uptime for the host machine running
the FastAPI backend (explicitly not real IoMT medical-device sensor telemetry).
"""

import time
from typing import Any, Dict, Optional
import psutil


class SystemService:
    """Provides non-blocking host/application-machine resource metrics."""

    MEASUREMENT_SCOPE = "host_application_machine_only_not_iomt_medical_device"
    SCOPE_NOTE = (
        "These CPU, RAM, and uptime metrics measure the host/application machine "
        "running the FastAPI backend, NOT physical IoMT medical devices or patient sensors."
    )

    def __init__(self, start_monotonic: Optional[float] = None):
        self.start_monotonic = (
            float(start_monotonic) if start_monotonic is not None else time.monotonic()
        )
        # Prime psutil CPU baseline so subsequent cpu_percent(interval=None) calls are non-blocking
        psutil.cpu_percent(interval=None)

    def get_uptime_seconds(self) -> float:
        """Returns elapsed backend uptime in seconds."""
        return float(max(0.0, time.monotonic() - self.start_monotonic))

    def get_system_metrics(self) -> Dict[str, Any]:
        """Collects CPU, virtual memory, and backend uptime using psutil."""
        cpu_pct = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        bytes_per_mb = 1024.0 * 1024.0

        return {
            "measurement_scope": self.MEASUREMENT_SCOPE,
            "note": self.SCOPE_NOTE,
            "cpu_usage_percent": cpu_pct,
            "ram_usage_percent": float(vm.percent),
            "ram_used_bytes": int(vm.used),
            "ram_used_mb": round(float(vm.used) / bytes_per_mb, 2),
            "ram_available_bytes": int(vm.available),
            "ram_available_mb": round(float(vm.available) / bytes_per_mb, 2),
            "ram_total_mb": round(float(vm.total) / bytes_per_mb, 2),
            "backend_uptime_seconds": round(self.get_uptime_seconds(), 3),
        }
