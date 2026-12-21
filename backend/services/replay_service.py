"""
Controlled Recorded WUSTL Traffic Replay and Alert Generation Service (Phase 6, Step 3).
- Streams approved WUSTL CSVs incrementally using pandas chunksize (no full copy in RAM).
- Uses shared InferenceCoordinator (global concurrency <= 1).
- Keeps ground-truth labels strictly separated from operational alerts.
- Enforces 5-state lifecycle: stopped | running | stopping | completed | error.
"""

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Deque, Dict, List, Optional
import uuid
import pandas as pd

from backend.schemas.replay import EXPECTED_SOURCE_INPUT_MODE
from backend.services.inference_coordinator import InferenceCoordinator
from backend.services.security_utils import sanitize_error_message

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_EVENTS_MAXLEN = 500
DEFAULT_ALERTS_MAXLEN = 200
DEFAULT_STOP_TIMEOUT_SEC = 5.0
MAX_CONSECUTIVE_ERRORS = 5
GROUND_TRUTH_COLUMNS = ("Label", "Attack_Category_Code", "Attack_Category", "Attack Category")

SIMULATION_NOTE = (
    "Simulated replay of recorded WUSTL-EHMS-2020 dataset traffic, "
    "NOT live medical-device network capture. Timestamps use the replay application clock."
)


class ReplayConflictError(Exception):
    """Raised when attempting to start a replay while another session is running or stopping."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_error_message(exc: Exception, sensitive_paths: List[Path]) -> str:
    """Strips filesystem paths from error strings before exposing via API."""
    return sanitize_error_message(exc, sensitive_paths)


class ReplayService:
    """Thread-safe incremental CSV replay and attack alert service."""

    def __init__(
        self,
        coordinator: InferenceCoordinator,
        project_root: Optional[Path] = None,
        fixture_csv_path: Optional[Path] = None,
        events_maxlen: int = DEFAULT_EVENTS_MAXLEN,
        alerts_maxlen: int = DEFAULT_ALERTS_MAXLEN,
        stop_timeout_sec: float = DEFAULT_STOP_TIMEOUT_SEC,
        max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS,
    ):
        self.coordinator = coordinator
        self.project_root = (Path(project_root) if project_root else PROJECT_ROOT).resolve()
        # Only injectable programmatically in tests; never exposed over HTTP.
        self._fixture_csv_path = Path(fixture_csv_path).resolve() if fixture_csv_path else None
        self.events_maxlen = int(events_maxlen)
        self.alerts_maxlen = int(alerts_maxlen)
        self.stop_timeout_sec = float(stop_timeout_sec)
        self.max_consecutive_errors = int(max_consecutive_errors)

        self._approved_sources: Dict[str, Path] = {
            "wustl_processed_test": (self.project_root / "dataset" / "processed" / "test.csv").resolve(),
            "wustl_raw": (
                self.project_root
                / "dataset"
                / "raw"
                / "WUSTL_EHMS_2020"
                / "wustl-ehms-2020_with_attacks_categories.csv"
            ).resolve(),
        }

        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._status: str = "stopped"
        self._is_running: bool = False
        self._termination_pending: bool = False
        self._status_detail: Optional[str] = None

        self._model_id: Optional[str] = None
        self._source_dataset: Optional[str] = None
        self._input_mode: Optional[str] = None
        self._batch_size: Optional[int] = None
        self._interval_ms: Optional[int] = None
        self._max_records: Optional[int] = None
        self._continuous: bool = False
        self._passes_completed: int = 0

        self._processed_count: int = 0
        self._normal_count: int = 0
        self._attack_alert_count: int = 0
        self._high_severity_count: int = 0
        self._medium_severity_count: int = 0
        self._error_count: int = 0
        self._last_error: Optional[str] = None
        self._started_at: Optional[str] = None
        self._stopped_at: Optional[str] = None

        self._eval_counts: Optional[Dict[str, int]] = None
        self._events: Deque[Dict[str, Any]] = deque(maxlen=self.events_maxlen)
        self._alerts: Deque[Dict[str, Any]] = deque(maxlen=self.alerts_maxlen)

    def _resolve_csv_path(self, source_dataset: str) -> Path:
        """Resolves and validates only approved WUSTL CSV paths (or injected test fixture)."""
        if source_dataset not in self._approved_sources:
            raise ValueError(f"Unsupported source_dataset '{source_dataset}'.")
        if self._fixture_csv_path is not None:
            return self._fixture_csv_path

        resolved = self._approved_sources[source_dataset]
        dataset_root = (self.project_root / "dataset").resolve()
        if not resolved.is_relative_to(dataset_root):
            raise ValueError("Resolved dataset path escapes approved dataset directory.")
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"Approved dataset file not available for '{source_dataset}'.")
        return resolved

    def _sync_worker_state_locked(self) -> None:
        """Finalizes stopping -> stopped once a terminated worker is observed."""
        if (
            self._status == "stopping"
            and self._worker_thread is not None
            and not self._worker_thread.is_alive()
        ):
            self._status = "stopped"
            self._is_running = False
            self._termination_pending = False
            self._status_detail = None
            if self._stopped_at is None:
                self._stopped_at = _utc_now_iso()

    def _snapshot_status_locked(self) -> Dict[str, Any]:
        self._sync_worker_state_locked()
        eval_copy = dict(self._eval_counts) if self._eval_counts is not None else None
        return {
            "status": self._status,
            "is_running": self._is_running,
            "termination_pending": self._termination_pending,
            "status_detail": self._status_detail,
            "model_id": self._model_id,
            "source_dataset": self._source_dataset,
            "input_mode": self._input_mode,
            "batch_size": self._batch_size,
            "interval_ms": self._interval_ms,
            "max_records": self._max_records,
            "continuous": self._continuous,
            "passes_completed": self._passes_completed,
            "processed_count": self._processed_count,
            "normal_count": self._normal_count,
            "attack_alert_count": self._attack_alert_count,
            "severity_breakdown": {
                "high": self._high_severity_count,
                "medium": self._medium_severity_count,
            },
            "error_count": self._error_count,
            "last_error": self._last_error,
            "started_at": self._started_at,
            "stopped_at": self._stopped_at,
            "timestamp_source": "replay_application_clock",
            "simulation_note": SIMULATION_NOTE,
            "evaluation_summary": eval_copy,
        }

    def get_status(self) -> Dict[str, Any]:
        """Returns current replay status and counters."""
        with self._state_lock:
            return self._snapshot_status_locked()

    def get_recent_events(self, limit: int = 50) -> Dict[str, Any]:
        """Returns up to `limit` newest buffered prediction events."""
        bounded_limit = max(1, min(int(limit), self.events_maxlen))
        with self._state_lock:
            all_events = list(self._events)
        recent = list(reversed(all_events[-bounded_limit:]))
        return {
            "total_buffered": len(all_events),
            "returned_count": len(recent),
            "max_buffer_size": self.events_maxlen,
            "timestamp_source": "replay_application_clock",
            "timestamp_scope": "batch",
            "inference_latency_scope": "batch_amortized_per_sample",
            "events": recent,
        }

    def get_recent_alerts(self, limit: int = 50) -> Dict[str, Any]:
        """Returns up to `limit` newest buffered attack alerts."""
        bounded_limit = max(1, min(int(limit), self.alerts_maxlen))
        with self._state_lock:
            all_alerts = list(self._alerts)
        recent = list(reversed(all_alerts[-bounded_limit:]))
        return {
            "total_buffered": len(all_alerts),
            "returned_count": len(recent),
            "max_buffer_size": self.alerts_maxlen,
            "timestamp_source": "replay_application_clock",
            "timestamp_scope": "batch",
            "inference_latency_scope": "batch_amortized_per_sample",
            "alerts": recent,
        }

    def start_replay(
        self,
        model_id: str,
        source_dataset: str,
        input_mode: str,
        batch_size: int = 25,
        interval_ms: int = 200,
        max_records: Optional[int] = None,
        continuous: bool = False,
    ) -> Dict[str, Any]:
        """Validates configuration and starts a single background replay worker.

        With ``continuous=True`` the worker goes back to the first row when it
        reaches the end of the CSV, so records keep arriving like a live
        gateway feed until the user presses Stop (or ``max_records`` is hit).
        """
        self.coordinator.model_service.validate_model_id(model_id)
        expected_mode = EXPECTED_SOURCE_INPUT_MODE.get(source_dataset)
        if expected_mode is None or input_mode != expected_mode:
            raise ValueError(
                f"source_dataset '{source_dataset}' requires input_mode '{expected_mode}', got '{input_mode}'."
            )
        csv_path = self._resolve_csv_path(source_dataset)

        with self._state_lock:
            self._sync_worker_state_locked()
            worker_alive = self._worker_thread is not None and self._worker_thread.is_alive()
            if self._status in {"running", "stopping"} or worker_alive:
                raise ReplayConflictError(
                    f"Cannot start replay while previous session is '{self._status}'."
                )

            self._status = "running"
            self._is_running = True
            self._termination_pending = False
            self._status_detail = None

            self._model_id = model_id
            self._source_dataset = source_dataset
            self._input_mode = input_mode
            self._batch_size = int(batch_size)
            self._interval_ms = int(interval_ms)
            self._max_records = int(max_records) if max_records is not None else None
            self._continuous = bool(continuous)
            self._passes_completed = 0

            self._processed_count = 0
            self._normal_count = 0
            self._attack_alert_count = 0
            self._high_severity_count = 0
            self._medium_severity_count = 0
            self._error_count = 0
            self._last_error = None
            self._started_at = _utc_now_iso()
            self._stopped_at = None
            self._eval_counts = None
            self._events.clear()
            self._alerts.clear()

            self._stop_event.clear()
            worker = threading.Thread(
                target=self._run_worker,
                args=(
                    csv_path,
                    model_id,
                    input_mode,
                    int(batch_size),
                    int(interval_ms),
                    self._max_records,
                    self._continuous,
                ),
                name="iomt-replay-worker",
                daemon=True,
            )
            self._worker_thread = worker
            worker.start()
            return self._snapshot_status_locked()

    def stop_replay(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """
        Deterministically signals stop, waits up to timeout for worker termination,
        and never reports 'stopped' while the worker remains alive.
        """
        with self._state_lock:
            self._sync_worker_state_locked()
            worker = self._worker_thread
            if worker is None or not worker.is_alive():
                if self._status == "stopping":
                    self._status = "stopped"
                    self._is_running = False
                    self._termination_pending = False
                    self._status_detail = None
                    self._stopped_at = self._stopped_at or _utc_now_iso()
                return self._snapshot_status_locked()

            self._status = "stopping"
            self._is_running = True
            self._status_detail = "Stop requested; awaiting active batch completion."
            self._stop_event.set()

        join_timeout = self.stop_timeout_sec if timeout is None else max(0.0, float(timeout))
        worker.join(timeout=join_timeout)

        with self._state_lock:
            if worker.is_alive():
                self._status = "stopping"
                self._is_running = True
                self._termination_pending = True
                self._status_detail = (
                    "Worker termination pending; stop timeout expired while current batch is finishing."
                )
            else:
                if self._status in {"stopping", "running"}:
                    self._status = "stopped"
                    self._is_running = False
                    self._termination_pending = False
                    self._status_detail = None
                    self._stopped_at = _utc_now_iso()
            return self._snapshot_status_locked()

    def _run_worker(
        self,
        csv_path: Path,
        model_id: str,
        input_mode: str,
        batch_size: int,
        interval_ms: int,
        max_records: Optional[int],
        continuous: bool = False,
    ) -> None:
        sensitive_paths = [self.project_root, csv_path]
        consecutive_errors = 0
        fatal_error = False
        row_offset = 0

        try:
            while True:
                rows_this_pass = 0
                with pd.read_csv(csv_path, chunksize=batch_size) as reader:
                    for chunk in reader:
                        if self._stop_event.is_set():
                            break
                        if len(chunk) == 0:
                            continue

                        if max_records is not None:
                            remaining = max_records - row_offset
                            if remaining <= 0:
                                break
                            if len(chunk) > remaining:
                                chunk = chunk.iloc[:remaining]

                        # Separate ground-truth labels strictly BEFORE inference
                        gt_labels: Optional[List[int]] = None
                        if "Label" in chunk.columns:
                            try:
                                gt_labels = [int(v) for v in chunk["Label"].tolist()]
                            except (ValueError, TypeError):
                                gt_labels = None

                        drop_gt = [c for c in GROUND_TRUTH_COLUMNS if c in chunk.columns]
                        feature_chunk = chunk.drop(columns=drop_gt) if drop_gt else chunk

                        try:
                            batch_result = self.coordinator.predict_batch(
                                feature_chunk,
                                model_id=model_id,
                                input_mode=input_mode,
                            )
                        except Exception as exc:
                            sanitized = _sanitize_error_message(exc, sensitive_paths)
                            consecutive_errors += 1
                            with self._state_lock:
                                self._error_count += 1
                                self._last_error = sanitized
                            row_offset += len(chunk)
                            rows_this_pass += len(chunk)
                            if consecutive_errors >= self.max_consecutive_errors:
                                fatal_error = True
                                break
                            if interval_ms > 0 and not self._stop_event.is_set():
                                self._stop_event.wait(timeout=interval_ms / 1000.0)
                            continue

                        consecutive_errors = 0
                        batch_id = str(uuid.uuid4())
                        now_ts = _utc_now_iso()
                        preds = batch_result["predictions"]
                        latency_per_sample = float(batch_result["latency_ms_per_sample"])

                        new_events: List[Dict[str, Any]] = []
                        new_alerts: List[Dict[str, Any]] = []
                        batch_normal = 0
                        batch_attack = 0
                        batch_high = 0
                        batch_medium = 0
                        tp = fp = tn = fn = eval_n = 0

                        with self._state_lock:
                            for idx, pred_item in enumerate(preds):
                                evt_id = str(uuid.uuid4())
                                rec_idx = row_offset + idx
                                pred_label = int(pred_item["predicted_label"])
                                pred_class = str(pred_item["predicted_class"])
                                attack_prob = float(pred_item["attack_probability"])

                                new_events.append(
                                    {
                                        "event_id": evt_id,
                                        "batch_id": batch_id,
                                        "record_index": rec_idx,
                                        "timestamp": now_ts,
                                        "timestamp_source": "replay_application_clock",
                                        "timestamp_scope": "batch",
                                        "model_id": model_id,
                                        "prediction": pred_class,
                                        "predicted_label": pred_label,
                                        "attack_probability": attack_prob,
                                        "inference_latency_ms": latency_per_sample,
                                        "inference_latency_scope": "batch_amortized_per_sample",
                                    }
                                )

                                # Alert generated strictly from model prediction, NEVER ground truth
                                if pred_label == 1:
                                    batch_attack += 1
                                    sev = "high" if attack_prob >= 0.85 else "medium"
                                    if sev == "high":
                                        batch_high += 1
                                    else:
                                        batch_medium += 1
                                    new_alerts.append(
                                        {
                                            "alert_id": str(uuid.uuid4()),
                                            "event_id": evt_id,
                                            "batch_id": batch_id,
                                            "record_index": rec_idx,
                                            "timestamp": now_ts,
                                            "timestamp_source": "replay_application_clock",
                                            "timestamp_scope": "batch",
                                            "model_id": model_id,
                                            "prediction": "Attack",
                                            "attack_probability": attack_prob,
                                            "severity": sev,
                                            "inference_latency_ms": latency_per_sample,
                                            "inference_latency_scope": "batch_amortized_per_sample",
                                        }
                                    )
                                else:
                                    batch_normal += 1

                                if gt_labels is not None and idx < len(gt_labels):
                                    eval_n += 1
                                    gt = gt_labels[idx]
                                    if gt == 1 and pred_label == 1:
                                        tp += 1
                                    elif gt == 0 and pred_label == 1:
                                        fp += 1
                                    elif gt == 0 and pred_label == 0:
                                        tn += 1
                                    elif gt == 1 and pred_label == 0:
                                        fn += 1

                            self._events.extend(new_events)
                            self._alerts.extend(new_alerts)
                            self._processed_count += len(preds)
                            self._normal_count += batch_normal
                            self._attack_alert_count += batch_attack
                            self._high_severity_count += batch_high
                            self._medium_severity_count += batch_medium

                            if eval_n > 0:
                                if self._eval_counts is None:
                                    self._eval_counts = {
                                        "evaluated_records": 0,
                                        "true_positive": 0,
                                        "false_positive": 0,
                                        "true_negative": 0,
                                        "false_negative": 0,
                                    }
                                self._eval_counts["evaluated_records"] += eval_n
                                self._eval_counts["true_positive"] += tp
                                self._eval_counts["false_positive"] += fp
                                self._eval_counts["true_negative"] += tn
                                self._eval_counts["false_negative"] += fn

                        row_offset += len(chunk)
                        rows_this_pass += len(chunk)
                        if max_records is not None and row_offset >= max_records:
                            break
                        if interval_ms > 0 and not self._stop_event.is_set():
                            self._stop_event.wait(timeout=interval_ms / 1000.0)
                if fatal_error or self._stop_event.is_set() or not continuous:
                    break
                if max_records is not None and row_offset >= max_records:
                    break
                if rows_this_pass == 0:
                    break  # empty file: nothing to loop over
                with self._state_lock:
                    self._passes_completed += 1

        except Exception as exc:
            fatal_error = True
            sanitized = _sanitize_error_message(exc, sensitive_paths)
            with self._state_lock:
                self._error_count += 1
                self._last_error = sanitized

        with self._state_lock:
            self._is_running = False
            self._termination_pending = False
            self._status_detail = None
            self._stopped_at = _utc_now_iso()
            if self._stop_event.is_set() or self._status == "stopping":
                self._status = "stopped"
            elif fatal_error:
                self._status = "error"
            else:
                self._status = "completed"
