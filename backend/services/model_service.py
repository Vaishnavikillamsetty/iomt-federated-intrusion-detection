"""
IoMT Intrusion Detection System - Unified Model Inference Service (Phase 6, Step 1)
Loads and caches the authoritative WUSTL models:
- 'centralized_baseline': models/baseline/lightgbm_baseline.joblib
- 'federated_iid':        models/federated/iid/client_{0,1,2}_booster.txt + ensemble_meta.json
- 'federated_non_iid':    models/federated/non_iid/client_{0,1,2}_booster.txt + ensemble_meta.json

Strictly excludes Phase 5 noisy experimental models from production inference
and makes zero Differential Privacy claims.
"""

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from backend.services.preprocessing_service import (
    INPUT_MODE_PRESCALED,
    INPUT_MODE_RAW,
    PreprocessingService,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

MODEL_CENTRALIZED = "centralized_baseline"
MODEL_FEDERATED_IID = "federated_iid"
MODEL_FEDERATED_NON_IID = "federated_non_iid"
SUPPORTED_MODEL_IDS = (
    MODEL_CENTRALIZED,
    MODEL_FEDERATED_IID,
    MODEL_FEDERATED_NON_IID,
)
ENSEMBLE_DECISION_THRESHOLD = 0.5


class UnifiedModelService:
    """
    Cached multi-model inference service preserving exact Phase 3 and Phase 4
    inference, weighting, feature-order, and thresholding semantics.
    """

    def __init__(
        self,
        project_root: Optional[Path] = None,
        preprocessing_service: Optional[PreprocessingService] = None,
    ):
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self.preprocessor = preprocessing_service or PreprocessingService(
            preprocessor_path=self.project_root / "models" / "baseline" / "preprocessor.joblib",
            feature_names_path=self.project_root / "dataset" / "processed" / "feature_names.json",
        )
        self.feature_columns: List[str] = list(self.preprocessor.feature_columns)

        self._centralized_model = None
        self._federated_boosters: Dict[str, Dict[int, lgb.Booster]] = {}
        self._federated_weights: Dict[str, Dict[int, float]] = {}
        self._model_artifacts: Dict[str, Dict[str, Any]] = {}

        self._load_and_cache_all_models()

    def _load_and_cache_all_models(self) -> None:
        """Loads and caches centralized baseline and Phase 4 federated ensembles at startup."""
        # 1. Centralized Baseline (Phase 3)
        baseline_path = self.project_root / "models" / "baseline" / "lightgbm_baseline.joblib"
        if not baseline_path.exists():
            raise FileNotFoundError(f"Centralized baseline artifact not found: {baseline_path}")
        baseline_artifact = joblib.load(baseline_path)
        baseline_features = list(baseline_artifact["feature_names"])
        if baseline_features != self.feature_columns:
            raise ValueError("Centralized baseline feature_names do not match feature_names.json")
        self._centralized_model = baseline_artifact["model"]
        self._model_artifacts[MODEL_CENTRALIZED] = {
            "model_id": MODEL_CENTRALIZED,
            "model_type": "Centralized LightGBM Classifier (Phase 3)",
            "artifact_paths": [str(baseline_path)],
            "num_features": len(self.feature_columns),
        }

        # 2. Federated Ensembles (Phase 4: IID & Non-IID)
        for model_id, subdir in (
            (MODEL_FEDERATED_IID, "iid"),
            (MODEL_FEDERATED_NON_IID, "non_iid"),
        ):
            fed_dir = self.project_root / "models" / "federated" / subdir
            meta_path = fed_dir / "ensemble_meta.json"
            if not meta_path.exists():
                raise FileNotFoundError(f"Ensemble metadata not found: {meta_path}")

            with open(meta_path, "r") as f:
                meta = json.load(f)
            raw_weights = meta["client_weights"]
            if set(str(k) for k in raw_weights.keys()) != {"0", "1", "2"}:
                raise ValueError(f"Expected client_weights keys {{'0','1','2'}} in {meta_path}")

            weights_by_cid: Dict[int, float] = {}
            for cid in (0, 1, 2):
                w = float(raw_weights[str(cid)])
                if not math.isfinite(w) or w < 0.0:
                    raise ValueError(f"Invalid ensemble weight for {model_id} client {cid}: {w}")
                weights_by_cid[cid] = w

            total_w = sum(weights_by_cid.values())
            if abs(total_w - 1.0) > 1e-6:
                raise ValueError(f"Ensemble weights sum {total_w} differs from 1.0 in {meta_path}")
            # Preserve exact FederatedEnsembleEvaluator weight normalization semantics
            norm_weights = {cid: w / total_w for cid, w in weights_by_cid.items()}

            boosters_by_cid: Dict[int, lgb.Booster] = {}
            artifact_paths: List[str] = []
            for cid in (0, 1, 2):
                booster_path = fed_dir / f"client_{cid}_booster.txt"
                if not booster_path.exists():
                    raise FileNotFoundError(f"Federated booster artifact not found: {booster_path}")
                booster = lgb.Booster(model_file=str(booster_path))
                if booster.feature_name() != self.feature_columns:
                    raise ValueError(
                        f"Feature name/order mismatch in {booster_path}: "
                        f"expected {self.feature_columns}, got {booster.feature_name()}"
                    )
                boosters_by_cid[cid] = booster
                artifact_paths.append(str(booster_path))

            artifact_paths.append(str(meta_path))
            self._federated_boosters[model_id] = boosters_by_cid
            self._federated_weights[model_id] = norm_weights
            self._model_artifacts[model_id] = {
                "model_id": model_id,
                "model_type": f"Flower Soft-Voting LightGBM Ensemble ({subdir.upper()}, Phase 4)",
                "artifact_paths": artifact_paths,
                "client_weights": dict(norm_weights),
                "decision_threshold": ENSEMBLE_DECISION_THRESHOLD,
                "num_features": len(self.feature_columns),
            }

    @staticmethod
    def validate_model_id(model_id: str) -> str:
        """Rejects invalid or unauthorized model identifiers."""
        if not isinstance(model_id, str) or model_id not in SUPPORTED_MODEL_IDS:
            raise ValueError(
                f"Unsupported model_id '{model_id}'. "
                f"Supported models: {SUPPORTED_MODEL_IDS}."
            )
        return model_id

    def list_models(self) -> Dict[str, Dict[str, Any]]:
        """Returns read-only metadata for all loaded models."""
        return {k: dict(v) for k, v in self._model_artifacts.items()}

    def get_ensemble_weights(self, model_id: str) -> Dict[int, float]:
        """Returns cached sample weights for a federated model identifier."""
        mid = self.validate_model_id(model_id)
        if mid == MODEL_CENTRALIZED:
            raise ValueError(f"Model '{MODEL_CENTRALIZED}' is centralized and has no ensemble weights.")
        return dict(self._federated_weights[mid])

    def _run_model_inference(
        self,
        X_scaled: pd.DataFrame,
        model_id: str,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[int, np.ndarray]]]:
        """
        Executes cached model scoring while preserving exact Phase 3 and Phase 4
        inference and soft-voting semantics.
        """
        if model_id == MODEL_CENTRALIZED:
            preds = np.asarray(self._centralized_model.predict(X_scaled), dtype=int)
            probas = np.asarray(self._centralized_model.predict_proba(X_scaled)[:, 1], dtype=np.float64)
            return preds, probas, None

        boosters = self._federated_boosters[model_id]
        weights = self._federated_weights[model_id]
        weighted_probs = np.zeros(len(X_scaled), dtype=np.float64)
        client_probs: Dict[int, np.ndarray] = {}

        for cid in (0, 1, 2):
            p_k = np.asarray(boosters[cid].predict(X_scaled), dtype=np.float64)
            client_probs[cid] = p_k
            weighted_probs += weights[cid] * p_k

        preds = (weighted_probs >= ENSEMBLE_DECISION_THRESHOLD).astype(int)
        return preds, weighted_probs, client_probs

    def predict_record(
        self,
        record: Dict[str, Any],
        model_id: str,
        input_mode: str,
    ) -> Dict[str, Any]:
        """Scores a single network-flow + biometric record using a cached model."""
        if not isinstance(record, dict):
            raise TypeError(f"predict_record expects a dict, got {type(record).__name__}")
        batch_out = self.predict_batch([record], model_id=model_id, input_mode=input_mode)
        pred_entry = dict(batch_out["predictions"][0])
        pred_entry["model_id"] = batch_out["model_id"]
        pred_entry["input_mode"] = batch_out["input_mode"]
        pred_entry["inference_latency_ms"] = batch_out["inference_latency_ms"]
        return pred_entry

    def predict_batch(
        self,
        data: Union[List[Dict[str, Any]], pd.DataFrame],
        model_id: str,
        input_mode: str,
    ) -> Dict[str, Any]:
        """Scores a batch of records or DataFrame using a cached model."""
        mid = self.validate_model_id(model_id)
        mode = self.preprocessor.validate_input_mode(input_mode)

        start_t = time.perf_counter()
        X_scaled = self.preprocessor.preprocess(data, input_mode=mode)
        preds, probas, client_probs = self._run_model_inference(X_scaled, mid)
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        records_out: List[Dict[str, Any]] = []
        for idx in range(len(preds)):
            label = int(preds[idx])
            prob = float(probas[idx])
            item: Dict[str, Any] = {
                "predicted_label": label,
                "predicted_class": "Attack" if label == 1 else "Normal",
                "attack_probability": prob,
                "is_intrusion": bool(label == 1),
            }
            if client_probs is not None:
                item["client_probabilities"] = {
                    str(cid): float(client_probs[cid][idx]) for cid in (0, 1, 2)
                }
            records_out.append(item)

        n_samples = len(records_out)
        return {
            "model_id": mid,
            "input_mode": mode,
            "num_samples": n_samples,
            "inference_latency_ms": float(elapsed_ms),
            "latency_ms_per_sample": float(elapsed_ms / n_samples),
            "predictions": records_out,
        }
