"""
PURPOSE: Plays recorded traffic of the three datasets like a live stream and raises alerts.
WHY:     We have no real hospital network. With a replay we can still show how the system
         works in real time.
HOW:     1. read a few rows from the CSV file (one batch); with all three datasets the files
            take turns: WUSTL, ECU-IoHT, CICIoMT2024, WUSTL, ...
         2. put the real labels aside, so the model cannot see them
         3. ask the model: Normal or Attack?
         4. save an event for every record and an alert for every attack
         5. wait a short time, then read the next rows
         The replay runs in its own thread, so the website stays usable.

VIVA: Is this live traffic?
      No. It is recorded traffic, played in small batches. The page says this too.
VIVA: How are three datasets played together?
      Every dataset has its own file and its own model, because the features are different.
      The batches take turns, and every answer is counted for its own dataset.
VIVA: Does the alert use the real label?
      No. The alert uses only the answer of the model. The real label is used only to count
      how many answers were correct.
VIVA: What is a high alert?
      Attack probability 0.85 or more. From 0.5 up to 0.85 the alert is medium.
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Deque, Dict, List, Optional, Tuple
import uuid
import pandas as pd

from backend.schemas.replay import (
    ALL_DATASETS,
    ALL_DATASETS_SOURCES,
    EXPECTED_SOURCE_INPUT_MODE,
    SOURCE_DATASET_ID,
    dataset_of_model,
)
from backend.services.inference_coordinator import InferenceCoordinator
from backend.services.security_utils import sanitize_error_message

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_EVENTS_MAXLEN = 500
DEFAULT_ALERTS_MAXLEN = 200
DEFAULT_STOP_TIMEOUT_SEC = 5.0
MAX_CONSECUTIVE_ERRORS = 5
HIGH_ALERT_PROBABILITY = 0.85
# These columns hold the real answer. The model must never see them.
GROUND_TRUTH_COLUMNS = ("Label", "Attack_Category_Code", "Attack_Category", "Attack Category")

SIMULATION_NOTE = (
    "Simulated replay of recorded dataset traffic (WUSTL-EHMS-2020, ECU-IoHT, CICIoMT2024), "
    "NOT live medical-device network capture. Timestamps use the replay application clock."
)
EMPTY_EVALUATION = {
    "evaluated_records": 0,
    "true_positive": 0,  # attack, and the model said Attack
    "false_positive": 0,  # normal, but the model said Attack (false alarm)
    "true_negative": 0,  # normal, and the model said Normal
    "false_negative": 0,  # attack, but the model said Normal (missed attack)
}


@dataclass(frozen=True)
class RecordedStream:
    """PURPOSE: One recorded file, and the model that checks it."""

    dataset_id: str
    csv_path: Path
    model_id: str
    input_mode: str


class ReplayConflictError(Exception):
    """PURPOSE: Raised when a replay is started while another one is still running."""


def _utc_now_iso() -> str:
    """PURPOSE: The time now, as text."""
    return datetime.now(timezone.utc).isoformat()


class ReplayService:
    """
    PURPOSE: Starts, stops and watches one replay.
    WHY:     The replay thread and the website use the same counters at the same time. The
             lock (_state_lock) lets only one of them read or change the counters at a time.

    Status:  stopped -> running -> completed   (all rows were played)
                                -> stopped     (the user pressed Stop)
                                -> error       (5 batches failed one after another)
    """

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
        # Tests can give a small file here. The website cannot.
        self._fixture_csv_path = Path(fixture_csv_path).resolve() if fixture_csv_path else None
        self.events_maxlen = int(events_maxlen)
        self.alerts_maxlen = int(alerts_maxlen)
        self.stop_timeout_sec = float(stop_timeout_sec)
        self.max_consecutive_errors = int(max_consecutive_errors)

        self._approved_sources: Dict[str, Path] = {
            # Test rows that were not used for training (made by data_processing/make_raw_test_split.py).
            "wustl_raw_test": (self.project_root / "dataset" / "processed" / "wustl_raw_test.csv").resolve(),
            "wustl_processed_test": (self.project_root / "dataset" / "processed" / "test.csv").resolve(),
            "ecu_ioht_raw_test": (
                self.project_root / "dataset" / "processed" / "ecu_ioht_raw_test.csv"
            ).resolve(),
            "ciciomt2024_raw_test": (
                self.project_root / "dataset" / "processed" / "ciciomt2024_raw_test.csv"
            ).resolve(),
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
        self._per_dataset: Dict[str, Dict[str, int]] = {}
        self._events: Deque[Dict[str, Any]] = deque(maxlen=self.events_maxlen)
        self._alerts: Deque[Dict[str, Any]] = deque(maxlen=self.alerts_maxlen)

    def _resolve_csv_path(self, source_dataset: str) -> Path:
        """PURPOSE: Finds the CSV file. Only the files in _approved_sources can be used."""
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

    def _make_streams(self, source_dataset: str, model_id: str, input_mode: str) -> List[RecordedStream]:
        """
        PURPOSE: The files to play, each with its own model.
        OUTPUT:  One stream, or three streams for "all_datasets_test".
        """
        if source_dataset != "all_datasets_test":
            self.coordinator.model_service.validate_model_id(model_id)
            path = self._resolve_csv_path(source_dataset)
            return [RecordedStream(SOURCE_DATASET_ID[source_dataset], path, model_id, input_mode)]

        kind_of_model = model_id.split("__", 1)[1]
        streams = []
        for source in ALL_DATASETS_SOURCES:
            dataset_id = SOURCE_DATASET_ID[source]
            own_model = self.coordinator.model_service.validate_model_id(f"{dataset_id}__{kind_of_model}")
            streams.append(
                RecordedStream(
                    dataset_id, self._resolve_csv_path(source), own_model, EXPECTED_SOURCE_INPUT_MODE[source]
                )
            )
        return streams

    def _sync_worker_state_locked(self) -> None:
        """PURPOSE: Changes "stopping" to "stopped" when the replay thread has ended."""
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
        """PURPOSE: A copy of the status and all counters. The caller must hold the lock."""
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
            "per_dataset": {dataset_id: dict(counts) for dataset_id, counts in self._per_dataset.items()},
        }

    def get_status(self) -> Dict[str, Any]:
        """PURPOSE: The status and counters for the website."""
        with self._state_lock:
            return self._snapshot_status_locked()

    def get_recent_events(self, limit: int = 50) -> Dict[str, Any]:
        """PURPOSE: The newest predictions, at most `limit`."""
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
        """PURPOSE: The newest attack alerts, at most `limit`."""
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
    ) -> Dict[str, Any]:
        """
        PURPOSE: Starts a replay in its own thread.
        INPUT:   model_id       - which model checks the records
                 source_dataset - which recorded file is played
                 batch_size     - records per step, interval_ms - pause between steps
                 max_records    - stop after this many records (None = whole file)
        """
        plays_all = source_dataset == "all_datasets_test"
        if plays_all != (dataset_of_model(model_id) == ALL_DATASETS):
            raise ValueError(f"model '{model_id}' does not fit source_dataset '{source_dataset}'.")
        expected_mode = EXPECTED_SOURCE_INPUT_MODE.get(source_dataset)
        if expected_mode is None or input_mode != expected_mode:
            raise ValueError(
                f"source_dataset '{source_dataset}' requires input_mode '{expected_mode}', got '{input_mode}'."
            )
        streams = self._make_streams(source_dataset, model_id, input_mode)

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
            self._per_dataset = {
                stream.dataset_id: {
                    "processed_count": 0, "normal_count": 0, "attack_alert_count": 0, **EMPTY_EVALUATION
                }
                for stream in streams
            }
            self._events.clear()
            self._alerts.clear()

            self._stop_event.clear()
            worker = threading.Thread(
                target=self._run_worker,
                args=(streams, int(batch_size), int(interval_ms), self._max_records),
                name="iomt-replay-worker",
                daemon=True,
            )
            self._worker_thread = worker
            worker.start()
            return self._snapshot_status_locked()

    def stop_replay(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """
        PURPOSE: Stops the replay.
        HOW:     Asks the thread to stop and waits for it. If the last batch needs longer
                 than the timeout, the status stays "stopping" until the thread has ended.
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

    # ----- The work of the replay thread -----

    def _run_worker(
        self,
        streams: List[RecordedStream],
        batch_size: int,
        interval_ms: int,
        max_records: Optional[int],
    ) -> None:
        """PURPOSE: Plays the recorded files from start to end, batch by batch."""
        failed = False
        try:
            failed = self._play_streams(streams, batch_size, interval_ms, max_records)
        except Exception as exc:
            failed = True
            self._save_error(exc, streams)
        self._finish(failed)

    def _play_streams(
        self, streams: List[RecordedStream], batch_size: int, interval_ms: int, max_records: Optional[int]
    ) -> bool:
        """
        PURPOSE: The main loop of the replay.
        HOW:     The streams take turns, one batch each. A stream that has no more rows leaves.
        OUTPUT:  True if too many batches failed one after another, otherwise False.
        """
        rows_played = 0
        errors_in_a_row = 0
        waiting = deque()
        try:
            for stream in streams:
                # chunksize reads only one batch at a time, so big files need little memory.
                waiting.append((stream, pd.read_csv(stream.csv_path, chunksize=batch_size, nrows=max_records)))

            while waiting and not self._stop_event.is_set():
                if max_records is not None and rows_played >= max_records:
                    break
                stream, batches = waiting.popleft()
                batch = next(batches, None)
                if batch is None:
                    batches.close()
                    continue
                waiting.append((stream, batches))
                if max_records is not None:
                    batch = batch.head(max_records - rows_played)
                if len(batch) == 0:  # the file has a header but no rows
                    continue

                records, real_labels = self._separate_labels(batch)
                try:
                    result = self.coordinator.predict_batch(
                        records, model_id=stream.model_id, input_mode=stream.input_mode
                    )
                except Exception as exc:
                    self._save_error(exc, streams)
                    errors_in_a_row += 1
                    if errors_in_a_row >= self.max_consecutive_errors:
                        return True
                else:
                    errors_in_a_row = 0
                    self._save_results(result, stream, rows_played, real_labels)

                rows_played += len(batch)
                # Waits for the pause time, but wakes up at once if the user presses Stop.
                self._stop_event.wait(timeout=interval_ms / 1000.0)
        finally:
            for _, batches in waiting:
                batches.close()
        return False

    @staticmethod
    def _separate_labels(batch: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[List[int]]]:
        """
        PURPOSE: Takes the real answers out of the records before the model sees them.
        OUTPUT:  the records without labels, and the real labels (None if there are none)
        """
        real_labels = None
        if "Label" in batch.columns:
            try:
                real_labels = [int(label) for label in batch["Label"].tolist()]
            except (ValueError, TypeError):
                real_labels = None
        label_columns = [column for column in GROUND_TRUTH_COLUMNS if column in batch.columns]
        return batch.drop(columns=label_columns), real_labels

    def _save_results(
        self, result: Dict[str, Any], stream: RecordedStream, first_row: int, real_labels: Optional[List[int]]
    ) -> None:
        """PURPOSE: Makes one event per record and one alert per attack, then updates the counters."""
        batch_id = str(uuid.uuid4())
        timestamp = _utc_now_iso()
        predictions = result["predictions"]

        events: List[Dict[str, Any]] = []
        alerts: List[Dict[str, Any]] = []
        for position, prediction in enumerate(predictions):
            shared = {
                "event_id": str(uuid.uuid4()),
                "batch_id": batch_id,
                "record_index": first_row + position,
                "timestamp": timestamp,
                "timestamp_source": "replay_application_clock",
                "timestamp_scope": "batch",
                "model_id": stream.model_id,
                "dataset_id": stream.dataset_id,
                "prediction": str(prediction["predicted_class"]),
                "attack_probability": float(prediction["attack_probability"]),
                "inference_latency_ms": float(result["latency_ms_per_sample"]),
                "inference_latency_scope": "batch_amortized_per_sample",
            }
            predicted_label = int(prediction["predicted_label"])
            events.append({**shared, "predicted_label": predicted_label})
            if predicted_label == 1:
                is_high = shared["attack_probability"] >= HIGH_ALERT_PROBABILITY
                alerts.append({**shared, "alert_id": str(uuid.uuid4()), "severity": "high" if is_high else "medium"})

        high_alerts = sum(alert["severity"] == "high" for alert in alerts)
        with self._state_lock:
            self._events.extend(events)
            self._alerts.extend(alerts)
            self._processed_count += len(events)
            self._normal_count += len(events) - len(alerts)
            self._attack_alert_count += len(alerts)
            self._high_severity_count += high_alerts
            self._medium_severity_count += len(alerts) - high_alerts
            own_counts = self._per_dataset[stream.dataset_id]
            own_counts["processed_count"] += len(events)
            own_counts["normal_count"] += len(events) - len(alerts)
            own_counts["attack_alert_count"] += len(alerts)
            if real_labels is not None:
                if self._eval_counts is None:
                    self._eval_counts = dict(EMPTY_EVALUATION)
                self._count_correct_answers(events, real_labels, [self._eval_counts, own_counts])

    @staticmethod
    def _count_correct_answers(
        events: List[Dict[str, Any]], real_labels: List[int], counters: List[Dict[str, int]]
    ) -> None:
        """
        PURPOSE: Compares the model's answers with the real labels.
        WHY:     Only for the score on the website. The alerts are already made at this point.
        INPUT:   counters - where to add the result: the whole replay, and this dataset
        """
        outcome_names = {
            (1, 1): "true_positive",
            (0, 1): "false_positive",
            (0, 0): "true_negative",
            (1, 0): "false_negative",
        }
        for event, real_label in zip(events, real_labels):
            outcome = outcome_names.get((real_label, event["predicted_label"]))
            for counts in counters:
                counts["evaluated_records"] += 1
                if outcome is not None:
                    counts[outcome] += 1

    def _save_error(self, exc: Exception, streams: List[RecordedStream]) -> None:
        """PURPOSE: Counts the error and keeps its text, without folder names of our computer."""
        with self._state_lock:
            self._error_count += 1
            self._last_error = sanitize_error_message(
                exc, [self.project_root, *(stream.csv_path for stream in streams)]
            )

    def _finish(self, failed: bool) -> None:
        """PURPOSE: Sets the final status when the replay thread ends."""
        with self._state_lock:
            self._is_running = False
            self._termination_pending = False
            self._status_detail = None
            self._stopped_at = _utc_now_iso()
            if self._stop_event.is_set() or self._status == "stopping":
                self._status = "stopped"
            elif failed:
                self._status = "error"
            else:
                self._status = "completed"
