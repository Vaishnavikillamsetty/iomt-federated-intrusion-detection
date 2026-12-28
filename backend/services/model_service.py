"""
PURPOSE: Decides Normal or Attack for new records, with any of the 33 loaded models.
WHY:     This is the heart of the backend. The predict page and the replay page both use it.
HOW:     1. find the model by its ID
         2. check the records and change them to numbers
         3. run the trees to get a probability from 0 to 1
         4. probability 0.5 or more = Attack, otherwise Normal

VIVA: How does one record become "Attack"?
      Every tree gives a small score. The scores are added and changed to a probability.
      If the probability is 0.5 or more, the answer is Attack.
VIVA: What is soft voting?
      The older method. Each gateway has its own model, and we take the weighted average of
      their probabilities. Our main method has one shared model instead.
"""

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from backend.services.model_loader import (
    ATTACK_THRESHOLD,
    DATASET_IDS,
    MODEL_CENTRALIZED,
    MODEL_FEDERATED_IID,
    MODEL_FEDERATED_NON_IID,
    MODEL_FEDLGBM,
    MODEL_FEDLGBM_DP,
    TASKS,
    LoadedModel,
    load_federated_tree_models,
    load_original_wustl_models,
    load_soft_voting_models,
    make_model_id,
)
from backend.services.preprocessing_service import INPUT_MODE_PRESCALED, INPUT_MODE_RAW, PreprocessingService
from backend.services.record_preparation import INPUT_MODE_RAW_DATASET, prepare_records

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

ENSEMBLE_DECISION_THRESHOLD = ATTACK_THRESHOLD
SUPPORTED_MODEL_IDS = (MODEL_CENTRALIZED, MODEL_FEDERATED_IID, MODEL_FEDERATED_NON_IID)
MODEL_VARIANTS = SUPPORTED_MODEL_IDS + (MODEL_FEDLGBM_DP, MODEL_FEDLGBM)
MULTI_DATASET_MODEL_IDS = tuple(
    make_model_id(dataset_id, task, variant)
    for task in TASKS
    for dataset_id in DATASET_IDS
    for variant in MODEL_VARIANTS
)
ALL_KNOWN_MODEL_IDS = SUPPORTED_MODEL_IDS + MULTI_DATASET_MODEL_IDS

Records = Union[List[Dict[str, Any]], pd.DataFrame]


class UnifiedModelService:
    """PURPOSE: Keeps all models in memory and makes predictions with them."""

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

        soft_voting_models, self.dataset_encoders = load_soft_voting_models(self.project_root)
        all_models = (
            load_original_wustl_models(self.project_root, self.feature_columns)
            + soft_voting_models
            + load_federated_tree_models(self.project_root)
        )
        self.models: Dict[str, LoadedModel] = {model.model_id: model for model in all_models}

    # ----- Information about the models -----

    def validate_model_id(self, model_id: str) -> str:
        """PURPOSE: Stops with a clear error if the model does not exist."""
        if not isinstance(model_id, str) or model_id not in self.models:
            raise ValueError(
                f"Unsupported or unloaded model_id '{model_id}'. Loaded models: {list(self.models)}."
            )
        return model_id

    def list_models(self) -> Dict[str, Dict[str, Any]]:
        """PURPOSE: Details of every loaded model, for GET /models."""
        return {model_id: dict(model.info) for model_id, model in self.models.items()}

    def list_dataset_schemas(self) -> Dict[str, Dict[str, Any]]:
        """PURPOSE: Tells the website which features each dataset needs."""
        schemas = {
            "wustl_ehms": self._dataset_schema("wustl_ehms", "WUSTL-EHMS-2020", self.feature_columns, ["Flgs"])
        }
        for dataset_id, encoder in self.dataset_encoders.items():
            schemas[dataset_id] = self._dataset_schema(
                dataset_id,
                str(encoder.get("display_name", dataset_id)),
                encoder["features"],
                encoder.get("categorical_features", []),
            )
        return schemas

    @staticmethod
    def _dataset_schema(dataset_id: str, name: str, features: List[str], text_features: List[str]) -> Dict[str, Any]:
        input_modes = [INPUT_MODE_RAW_DATASET, INPUT_MODE_PRESCALED]
        if dataset_id == "wustl_ehms":
            input_modes.insert(0, INPUT_MODE_RAW)
        return {
            "dataset_id": dataset_id,
            "display_name": name,
            "num_features": len(features),
            "feature_names": list(features),
            "categorical_features": list(text_features),
            "supported_input_modes": input_modes,
        }

    def get_ensemble_weights(self, model_id: str) -> Dict[int, float]:
        """PURPOSE: The weight of each gateway in a soft voting model."""
        model = self.models[self.validate_model_id(model_id)]
        if not model.is_soft_voting:
            raise ValueError(f"Model '{model_id}' is centralized and has no ensemble weights.")
        return dict(model.weights)

    # ----- Predictions -----

    def predict_record(self, record: Dict[str, Any], model_id: str, input_mode: str) -> Dict[str, Any]:
        """PURPOSE: Decides Normal or Attack for ONE record."""
        if not isinstance(record, dict):
            raise TypeError(f"predict_record expects a dict, got {type(record).__name__}")
        batch = self.predict_batch([record], model_id=model_id, input_mode=input_mode)
        result = dict(batch["predictions"][0])
        for name in ("model_id", "input_mode", "dataset_id", "task_type", "inference_latency_ms"):
            result[name] = batch[name]
        return result

    def predict_batch(self, data: Records, model_id: str, input_mode: str) -> Dict[str, Any]:
        """
        PURPOSE: Decides Normal or Attack for many records.
        INPUT:   data       - list of records, or a table
                 model_id   - which model to use
                 input_mode - what kind of values the records have (see record_preparation.py)
        OUTPUT:  One result per record, plus the time that was needed.
        """
        model = self.models[self.validate_model_id(model_id)]
        start = time.perf_counter()
        numbers = self._prepare(data, model, input_mode)
        probability, probability_per_gateway = self._run_model(numbers, model)
        milliseconds = (time.perf_counter() - start) * 1000.0

        predictions = self._describe_results(model, probability, probability_per_gateway)
        return {
            "model_id": model_id,
            "input_mode": input_mode,
            "dataset_id": model.dataset_id,
            "task_type": model.task,
            "num_samples": len(predictions),
            "inference_latency_ms": milliseconds,
            "latency_ms_per_sample": milliseconds / len(predictions),
            "predictions": predictions,
        }

    def _prepare(self, data: Records, model: LoadedModel, input_mode: str):
        """PURPOSE: Checks the records and changes them to numbers."""
        if model.encoder is None:
            # The three original WUSTL models have their own encoder and scaler.
            return self.preprocessor.preprocess(data, input_mode=input_mode)
        return prepare_records(data, model, input_mode)

    @staticmethod
    def _run_model(numbers, model: LoadedModel) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        """
        PURPOSE: Runs the trees.
        OUTPUT:  The final probability, and the probability of every single booster.
        HOW:     final = weight_1 x probability_1 + weight_2 x probability_2 + ...
                 A model with one booster has the weight 1, so nothing changes.
        """
        per_booster = {
            number: np.asarray(booster.predict(numbers), dtype=np.float64)
            for number, booster in model.boosters.items()
        }
        final = sum(model.weights[number] * probability for number, probability in per_booster.items())
        return final, per_booster

    @staticmethod
    def _describe_results(
        model: LoadedModel, probability: np.ndarray, per_gateway: Dict[int, np.ndarray]
    ) -> List[Dict[str, Any]]:
        """
        PURPOSE: Changes the probabilities into a clear answer for every record.
        HOW:     binary     - Attack if the probability is 0.5 or more
                 multiclass - the class with the highest probability;
                              attack probability = 1 - probability of Normal
        """
        is_binary = model.task == "binary"
        if is_binary:
            labels = (probability >= ATTACK_THRESHOLD).astype(int)
        else:
            labels = np.argmax(probability, axis=1)

        def attack_probability(values: np.ndarray, row: int) -> float:
            if is_binary:
                return float(values[row])
            return float(np.clip(1.0 - values[row, 0], 0.0, 1.0))

        results = []
        for row, label in enumerate(labels.tolist()):
            result = {
                "predicted_label": label,
                "predicted_class": model.class_names[label],
                "attack_probability": attack_probability(probability, row),
                "is_intrusion": label != 0,
                "class_probabilities": None,
            }
            if not is_binary:
                result["class_probabilities"] = {
                    name: float(probability[row, number]) for number, name in model.class_names.items()
                }
            if model.is_soft_voting:
                result["client_probabilities"] = {
                    str(gateway): attack_probability(values, row) for gateway, values in per_gateway.items()
                }
            results.append(result)
        return results
