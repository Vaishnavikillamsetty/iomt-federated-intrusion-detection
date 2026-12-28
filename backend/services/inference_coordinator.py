"""
PURPOSE: Lets only ONE prediction run at a time.
WHY:     The predict page and the replay can ask the same model at the same moment.
         Running them one after another is safe and keeps the computer responsive.
HOW:     A lock works like the key of a room: only the one with the key can go in.
         The global lock is taken first, then the lock of the model. Everyone uses the same
         order, so two threads can never wait for each other forever (deadlock).
"""

import threading
from typing import Any, Dict, List, Union
import pandas as pd

from backend.services.model_service import ALL_KNOWN_MODEL_IDS, UnifiedModelService


class InferenceCoordinator:
    """PURPOSE: Every prediction of the backend goes through this class."""

    def __init__(self, model_service: UnifiedModelService):
        self.model_service = model_service
        self._global_semaphore = threading.BoundedSemaphore(value=1)
        list_models_fn = getattr(model_service, "list_models", None)
        dynamic_ids = set(list_models_fn().keys()) if callable(list_models_fn) else set()
        registered_ids = set(ALL_KNOWN_MODEL_IDS) | dynamic_ids
        self._per_model_locks: Dict[str, threading.Lock] = {
            mid: threading.Lock() for mid in sorted(registered_ids)
        }
        self._metrics_lock = threading.Lock()
        self._active_inferences = 0
        self._max_concurrent_inferences = 0

    def _enter_inference(self) -> None:
        with self._metrics_lock:
            self._active_inferences += 1
            if self._active_inferences > self._max_concurrent_inferences:
                self._max_concurrent_inferences = self._active_inferences

    def _exit_inference(self) -> None:
        with self._metrics_lock:
            self._active_inferences -= 1

    def get_concurrency_stats(self) -> Dict[str, int]:
        """PURPOSE: How many predictions run now, and the most that ever ran together (tests use it)."""
        with self._metrics_lock:
            return {
                "active_inferences": self._active_inferences,
                "max_concurrent_inferences": self._max_concurrent_inferences,
            }

    def predict_record(
        self,
        record: Dict[str, Any],
        model_id: str,
        input_mode: str,
    ) -> Dict[str, Any]:
        """PURPOSE: Waits for its turn, then checks one record."""
        validated_id = self.model_service.validate_model_id(model_id)
        model_lock = self._per_model_locks[validated_id]
        with self._global_semaphore:
            with model_lock:
                self._enter_inference()
                try:
                    return self.model_service.predict_record(
                        record,
                        model_id=validated_id,
                        input_mode=input_mode,
                    )
                finally:
                    self._exit_inference()

    def predict_batch(
        self,
        data: Union[List[Dict[str, Any]], pd.DataFrame],
        model_id: str,
        input_mode: str,
    ) -> Dict[str, Any]:
        """PURPOSE: Waits for its turn, then checks many records."""
        validated_id = self.model_service.validate_model_id(model_id)
        model_lock = self._per_model_locks[validated_id]
        with self._global_semaphore:
            with model_lock:
                self._enter_inference()
                try:
                    return self.model_service.predict_batch(
                        data,
                        model_id=validated_id,
                        input_mode=input_mode,
                    )
                finally:
                    self._exit_inference()
