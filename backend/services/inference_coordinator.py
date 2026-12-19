"""
Shared Inference Concurrency Coordinator (Phase 6, Step 3).
Enforces global inference concurrency <= 1 via a BoundedSemaphore(1) paired with
shared per-model threading.Lock instances acquired in a fixed global order to
prevent concurrent LightGBM Booster calls and avoid deadlocks.
"""

import threading
from typing import Any, Dict, List, Union
import pandas as pd

from backend.services.model_service import ALL_KNOWN_MODEL_IDS, UnifiedModelService


class InferenceCoordinator:
    """
    Coordinates all model inference calls across HTTP prediction routes and
    the background replay worker using strict lock ordering:
      1. global_semaphore (BoundedSemaphore(1))
      2. per_model_locks[model_id]
    """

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
        """Returns observed active and peak concurrent inference counts."""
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
        """Thread-safe coordinated single-record inference."""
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
        """Thread-safe coordinated batch inference."""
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
