"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: First federated method, soft voting. One gateway trains its own complete model.
NOW:     In the main method, the gateway side is gateway_trainer.py.

Original notes:
IoMT Intrusion Detection System - Federated Client Module
Represents an isolated simulated IoMT client running Flower NumPyClient.
Trains local LightGBM model using strictly local training partition.
"""

import sys
import time
import io
import joblib
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
import lightgbm as lgb
import flwr as fl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.partitioner import IoMTDataPartitioner


class IoMTFlowerClient(fl.client.NumPyClient):
    """
    Flower NumPyClient wrapping local LightGBM training on an isolated IoMT client partition.
    Does NOT average tree weights.
    Serializes client model and sends sample count for weighted ensemble aggregation.
    """

    def __init__(
        self,
        client_id: int,
        partition_type: str = "iid",
        random_state: int = 42,
        partitioner: Optional[IoMTDataPartitioner] = None
    ):
        self.client_id = client_id
        self.partition_type = partition_type
        self.random_state = random_state
        self.partitioner = partitioner or IoMTDataPartitioner(random_state=random_state)

        # Load strictly local client data
        self.X_train, self.y_train, self.feature_names = self.partitioner.get_client_features_and_labels(
            client_id=self.client_id,
            partition_type=self.partition_type
        )
        self.num_samples = len(self.X_train)
        self.model = None
        self.last_training_time = 0.0

    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        """Returns serialized model bytes if trained, else empty list."""
        if self.model is None:
            return []
        model_str = self.model.booster_.model_to_string()
        model_bytes = np.frombuffer(model_str.encode("utf-8"), dtype=np.uint8)
        return [model_bytes]

    def fit(self, parameters: List[np.ndarray], config: Dict[str, Any]) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """
        Trains local LightGBM model on local data partition.
        Returns serialized booster string as byte array and local sample count n_k.
        """
        n_estimators = int(config.get("n_estimators", 150))
        learning_rate = float(config.get("learning_rate", 0.05))
        num_leaves = int(config.get("num_leaves", 31))

        clf = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            max_depth=-1,
            feature_fraction=0.85,
            bagging_fraction=0.85,
            bagging_freq=1,
            class_weight="balanced",
            random_state=self.random_state + self.client_id,
            verbose=-1,
            n_jobs=-1
        )

        start_time = time.time()
        clf.fit(self.X_train, self.y_train)
        self.last_training_time = time.time() - start_time
        self.model = clf

        # Serialize LightGBM booster model to string
        model_str = clf.booster_.model_to_string()
        model_bytes = np.frombuffer(model_str.encode("utf-8"), dtype=np.uint8)

        metrics = {
            "client_id": self.client_id,
            "train_samples": self.num_samples,
            "training_time_sec": float(self.last_training_time),
            "model_size_bytes": int(len(model_bytes)),
        }

        return [model_bytes], self.num_samples, metrics

    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, Any]) -> Tuple[float, int, Dict[str, Any]]:
        """Evaluates local model on local partition."""
        if self.model is None:
            return 0.0, self.num_samples, {"accuracy": 0.0}

        preds = self.model.predict(self.X_train)
        acc = float((preds == self.y_train).mean())
        return float(1.0 - acc), self.num_samples, {"local_accuracy": acc}
