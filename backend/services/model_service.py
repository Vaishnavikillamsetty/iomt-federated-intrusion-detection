"""
IoMT Intrusion Detection System - Unified Model Inference Service
Loads and caches:
1. Canonical WUSTL-EHMS-2020 models (Phase 3 & Phase 4 backward-compatible IDs):
   - 'centralized_baseline': models/baseline/lightgbm_baseline.joblib
   - 'federated_iid':        models/federated/iid/client_{0,1,2}_booster.txt + ensemble_meta.json
   - 'federated_non_iid':    models/federated/non_iid/client_{0,1,2}_booster.txt + ensemble_meta.json
2. Multi-dataset binary & multi-class models under models/multi/{dataset_id}/ (Step 2):
   - '{dataset_id}__{centralized_baseline,federated_iid,federated_non_iid}'
   - '{dataset_id}__multiclass__{centralized_baseline,federated_iid,federated_non_iid}'
   where dataset_id in ('wustl_ehms', 'ecu_ioht', 'ciciomt2024').
3. Federated LightGBM models trained with Flower + SecAgg+ (+ Differential Privacy) under
   models/fedlgbm/{dataset_id}/{binary,multiclass}/iid/ (see federated_learning/flower_app.py):
   - '{dataset_id}__fedlgbm_secagg_dp'  (SecAgg+ and (10, 1e-5)-DP, the abstract's setting)
   - '{dataset_id}__fedlgbm_secagg'     (SecAgg+ only, no DP noise)
   and the same with '__multiclass__'. These read raw (unscaled) feature values.

Strictly validates per-dataset feature schemas and rejects unknown or mismatched inputs.
"""

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from backend.services.preprocessing_service import (
    INPUT_MODE_PRESCALED,
    INPUT_MODE_RAW,
    KNOWN_RAW_METADATA_COLUMNS,
    KNOWN_TARGET_COLUMNS,
    PreprocessingService,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

INPUT_MODE_RAW_DATASET = "raw_dataset"
ALL_INPUT_MODES = (INPUT_MODE_RAW, INPUT_MODE_RAW_DATASET, INPUT_MODE_PRESCALED)

MODEL_CENTRALIZED = "centralized_baseline"
MODEL_FEDERATED_IID = "federated_iid"
MODEL_FEDERATED_NON_IID = "federated_non_iid"
MODEL_FEDLGBM_DP = "fedlgbm_secagg_dp"
MODEL_FEDLGBM = "fedlgbm_secagg"
FEDLGBM_MODEL_FILES = {MODEL_FEDLGBM_DP: "eps10_seed42.txt", MODEL_FEDLGBM: "epsinf_seed42.txt"}
SUPPORTED_MODEL_IDS = (
    MODEL_CENTRALIZED,
    MODEL_FEDERATED_IID,
    MODEL_FEDERATED_NON_IID,
)

MULTI_DATASET_IDS = ("wustl_ehms", "ecu_ioht", "ciciomt2024")
_VARIANTS = (MODEL_CENTRALIZED, MODEL_FEDERATED_IID, MODEL_FEDERATED_NON_IID, MODEL_FEDLGBM_DP, MODEL_FEDLGBM)
MULTI_DATASET_MODEL_IDS = tuple(
    [f"{did}__{var}" for did in MULTI_DATASET_IDS for var in _VARIANTS]
    + [f"{did}__multiclass__{var}" for did in MULTI_DATASET_IDS for var in _VARIANTS]
)
ALL_KNOWN_MODEL_IDS = SUPPORTED_MODEL_IDS + MULTI_DATASET_MODEL_IDS
ENSEMBLE_DECISION_THRESHOLD = 0.5


def load_booster(path: Union[str, Path]) -> lgb.Booster:
    """Load a LightGBM text model, tolerating Windows (CRLF) line endings.

    LightGBM model files store each tree's size in bytes (``tree_sizes=``).
    If git or an editor converts the file to CRLF on Windows, those sizes no
    longer match and LightGBM fails with "Model format error, expect a tree
    here". Normalising the line endings before parsing avoids that.
    """
    raw = Path(path).read_bytes()
    if b"\r\n" not in raw:
        return lgb.Booster(model_file=str(path))
    return lgb.Booster(model_str=raw.replace(b"\r\n", b"\n").decode("utf-8"))


class UnifiedModelService:
    """
    Cached multi-model & multi-dataset inference service preserving exact Phase 3/4
    WUSTL parity while adding strict per-dataset validation for ECU-IoHT and CICIoMT2024.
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

        # Multi-dataset caches keyed by dataset_id or prefixed model_id
        self._dataset_preprocessors: Dict[str, Dict[str, Any]] = {}
        self._multi_centralized: Dict[str, lgb.Booster] = {}
        self._multi_federated_boosters: Dict[str, Dict[int, lgb.Booster]] = {}
        self._multi_federated_weights: Dict[str, Dict[int, float]] = {}
        self._multi_model_specs: Dict[str, Dict[str, Any]] = {}
        self._fedlgbm_preprocessors: Dict[str, Dict[str, Any]] = {}

        self._load_and_cache_all_models()
        self._load_multi_dataset_models()
        self._load_fedlgbm_models()

    def _load_and_cache_all_models(self) -> None:
        """Loads and caches centralized baseline and Phase 4 federated ensembles at startup."""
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
            "dataset_id": "wustl_ehms",
            "task_type": "binary",
            "artifact_paths": [str(baseline_path)],
            "num_features": len(self.feature_columns),
            "feature_names": list(self.feature_columns),
            "class_names": ["Normal", "Attack"],
        }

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
            norm_weights = {cid: w / total_w for cid, w in weights_by_cid.items()}

            boosters_by_cid: Dict[int, lgb.Booster] = {}
            artifact_paths: List[str] = []
            for cid in (0, 1, 2):
                booster_path = fed_dir / f"client_{cid}_booster.txt"
                if not booster_path.exists():
                    raise FileNotFoundError(f"Federated booster artifact not found: {booster_path}")
                booster = load_booster(booster_path)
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
                "dataset_id": "wustl_ehms",
                "task_type": "binary",
                "artifact_paths": artifact_paths,
                "client_weights": dict(norm_weights),
                "decision_threshold": ENSEMBLE_DECISION_THRESHOLD,
                "num_features": len(self.feature_columns),
                "feature_names": list(self.feature_columns),
                "class_names": ["Normal", "Attack"],
            }

    def _load_multi_dataset_models(self) -> None:
        """Discovers and caches Step 2 dataset-prefixed models when models/multi exists."""
        multi_root = self.project_root / "models" / "multi"
        if not multi_root.exists():
            return

        for did in MULTI_DATASET_IDS:
            ds_dir = multi_root / did
            prep_path = ds_dir / "preprocessor.joblib"
            if not ds_dir.exists() or not prep_path.exists():
                continue

            prep = joblib.load(prep_path)
            features = list(prep["features"])
            self._dataset_preprocessors[did] = prep
            display_name = str(prep.get("display_name", did))

            for task in ("binary", "multiclass"):
                task_dir = ds_dir / task
                if not task_dir.exists():
                    continue
                class_map_raw = (
                    prep["binary_label_names"] if task == "binary" else prep["multiclass_names"]
                )
                class_map = {int(k): str(v) for k, v in class_map_raw.items()}
                ordered_names = [class_map[idx] for idx in sorted(class_map.keys())]

                # 1. Centralized variant
                cent_path = task_dir / "centralized_baseline" / "model.txt"
                if cent_path.exists():
                    cent_id = f"{did}__centralized_baseline" if task == "binary" else f"{did}__multiclass__centralized_baseline"
                    booster = load_booster(cent_path)
                    self._multi_centralized[cent_id] = booster
                    self._multi_model_specs[cent_id] = {
                        "dataset_id": did,
                        "task_type": task,
                        "variant": MODEL_CENTRALIZED,
                        "class_names": class_map,
                    }
                    self._model_artifacts[cent_id] = {
                        "model_id": cent_id,
                        "model_type": f"Centralized LightGBM ({display_name}, {task})",
                        "dataset_id": did,
                        "task_type": task,
                        "artifact_paths": [str(cent_path), str(prep_path)],
                        "num_features": len(features),
                        "feature_names": list(features),
                        "class_names": ordered_names,
                        "decision_threshold": ENSEMBLE_DECISION_THRESHOLD if task == "binary" else None,
                    }

                # 2. Federated IID and Non-IID variants
                for var_key in (MODEL_FEDERATED_IID, MODEL_FEDERATED_NON_IID):
                    fed_dir = task_dir / var_key
                    meta_path = fed_dir / "ensemble_meta.json"
                    if not meta_path.exists():
                        continue
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)

                    weights = {int(k): float(v) for k, v in meta["client_weights"].items()}
                    total_w = sum(weights.values())
                    norm_weights = {cid: w / total_w for cid, w in weights.items()}

                    boosters_by_cid: Dict[int, lgb.Booster] = {}
                    art_paths: List[str] = []
                    for cid in sorted(norm_weights.keys()):
                        bp = fed_dir / f"client_{cid}_booster.txt"
                        if not bp.exists():
                            raise FileNotFoundError(f"Federated booster not found: {bp}")
                        boosters_by_cid[cid] = load_booster(bp)
                        art_paths.append(str(bp))
                    art_paths.append(str(meta_path))
                    art_paths.append(str(prep_path))

                    fed_id = f"{did}__{var_key}" if task == "binary" else f"{did}__multiclass__{var_key}"
                    self._multi_federated_boosters[fed_id] = boosters_by_cid
                    self._multi_federated_weights[fed_id] = norm_weights
                    self._multi_model_specs[fed_id] = {
                        "dataset_id": did,
                        "task_type": task,
                        "variant": var_key,
                        "class_names": class_map,
                    }
                    part_label = "Non-IID Dirichlet a=0.5" if "non_iid" in var_key else "IID"
                    self._model_artifacts[fed_id] = {
                        "model_id": fed_id,
                        "model_type": f"Flower Soft-Voting LightGBM ({display_name}, {part_label}, {task})",
                        "dataset_id": did,
                        "task_type": task,
                        "artifact_paths": art_paths,
                        "client_weights": {int(k): float(v) for k, v in norm_weights.items()},
                        "decision_threshold": ENSEMBLE_DECISION_THRESHOLD if task == "binary" else None,
                        "num_features": len(features),
                        "feature_names": list(features),
                        "class_names": ordered_names,
                    }

    def _load_fedlgbm_models(self) -> None:
        """Loads the Flower + SecAgg+ (+DP) federated LightGBM models when present."""
        root = self.project_root / "models" / "fedlgbm"
        for did in MULTI_DATASET_IDS:
            prep_path = root / did / "preprocessor.joblib"
            if not prep_path.exists():
                continue
            prep = joblib.load(prep_path)
            self._fedlgbm_preprocessors[did] = prep
            features = list(prep["features"])
            display_name = str(prep.get("display_name", did))
            for task in ("binary", "multiclass"):
                class_map_raw = prep["binary_label_names"] if task == "binary" else prep["multiclass_names"]
                class_map = {int(k): str(v) for k, v in class_map_raw.items()}
                for variant, fname in FEDLGBM_MODEL_FILES.items():
                    path = root / did / task / "iid" / fname
                    if not path.exists():
                        continue
                    mid = f"{did}__{variant}" if task == "binary" else f"{did}__multiclass__{variant}"
                    self._multi_centralized[mid] = load_booster(path)
                    self._multi_model_specs[mid] = {
                        "dataset_id": did,
                        "task_type": task,
                        "variant": variant,
                        "class_names": class_map,
                        "raw_features": True,
                    }
                    privacy = "SecAgg+ and (10, 1e-5)-DP" if variant == MODEL_FEDLGBM_DP else "SecAgg+, no DP"
                    self._model_artifacts[mid] = {
                        "model_id": mid,
                        "model_type": f"Federated LightGBM via Flower ({display_name}, IID, {task}, {privacy})",
                        "dataset_id": did,
                        "task_type": task,
                        "artifact_paths": [str(path), str(prep_path)],
                        "num_features": len(features),
                        "feature_names": features,
                        "class_names": [class_map[i] for i in sorted(class_map)],
                        "decision_threshold": ENSEMBLE_DECISION_THRESHOLD if task == "binary" else None,
                    }

    def validate_model_id(self, model_id: str) -> str:
        """Rejects invalid or unauthorized model identifiers."""
        if not isinstance(model_id, str) or model_id not in self._model_artifacts:
            raise ValueError(
                f"Unsupported or unloaded model_id '{model_id}'. "
                f"Loaded models: {list(self._model_artifacts.keys())}."
            )
        return model_id

    def list_models(self) -> Dict[str, Dict[str, Any]]:
        """Returns read-only metadata for all loaded models."""
        return {k: dict(v) for k, v in self._model_artifacts.items()}

    def list_dataset_schemas(self) -> Dict[str, Dict[str, Any]]:
        """Returns feature schemas per dataset registered in this service."""
        schemas: Dict[str, Dict[str, Any]] = {
            "wustl_ehms": {
                "dataset_id": "wustl_ehms",
                "display_name": "WUSTL-EHMS-2020",
                "num_features": len(self.feature_columns),
                "feature_names": list(self.feature_columns),
                "categorical_features": ["Flgs"],
                "supported_input_modes": [INPUT_MODE_RAW, INPUT_MODE_RAW_DATASET, INPUT_MODE_PRESCALED],
            }
        }
        for did, prep in self._dataset_preprocessors.items():
            schemas[did] = {
                "dataset_id": did,
                "display_name": str(prep.get("display_name", did)),
                "num_features": len(prep["features"]),
                "feature_names": list(prep["features"]),
                "categorical_features": list(prep.get("categorical_features", [])),
                "supported_input_modes": (
                    [INPUT_MODE_RAW, INPUT_MODE_RAW_DATASET, INPUT_MODE_PRESCALED]
                    if did == "wustl_ehms"
                    else [INPUT_MODE_RAW_DATASET, INPUT_MODE_PRESCALED]
                ),
            }
        return schemas

    def get_ensemble_weights(self, model_id: str) -> Dict[int, float]:
        """Returns cached sample weights for a federated model identifier."""
        mid = self.validate_model_id(model_id)
        if mid in self._federated_weights:
            return dict(self._federated_weights[mid])
        if mid in self._multi_federated_weights:
            return dict(self._multi_federated_weights[mid])
        raise ValueError(f"Model '{mid}' is centralized and has no ensemble weights.")

    def _preprocess_multi_dataset(
        self,
        data: Union[List[Dict[str, Any]], pd.DataFrame],
        dataset_id: str,
        input_mode: str,
        raw_features: bool = False,
    ) -> np.ndarray:
        """Validates exact feature schema for a prefixed dataset model and prepares float32 matrix."""
        if not isinstance(input_mode, str) or input_mode not in ALL_INPUT_MODES:
            raise ValueError(f"Invalid input_mode '{input_mode}'. Must be one of {ALL_INPUT_MODES}.")
        if input_mode == INPUT_MODE_RAW and dataset_id != "wustl_ehms":
            raise ValueError(
                f"input_mode '{INPUT_MODE_RAW}' is only valid for WUSTL-EHMS-2020 models; "
                f"use '{INPUT_MODE_RAW_DATASET}' or '{INPUT_MODE_PRESCALED}' for dataset '{dataset_id}'."
            )

        if raw_features and input_mode == INPUT_MODE_PRESCALED:
            raise ValueError(
                f"input_mode '{INPUT_MODE_PRESCALED}' is not valid for federated LightGBM (fedlgbm) models: "
                f"they were trained on raw feature values. Use "
                f"'{INPUT_MODE_RAW if dataset_id == 'wustl_ehms' else INPUT_MODE_RAW_DATASET}'."
            )

        prep = (self._fedlgbm_preprocessors if raw_features else self._dataset_preprocessors)[dataset_id]
        expected_features: List[str] = list(prep["features"])
        cat_features: List[str] = list(prep.get("categorical_features", []))
        encoder = prep.get("categorical_encoder")
        scaler = prep.get("scaler")

        df = self.preprocessor._to_dataframe(data)
        optional = set(KNOWN_TARGET_COLUMNS)
        if raw_features and input_mode == INPUT_MODE_RAW:
            # Raw WUSTL captures also carry addresses, MACs and labels the model never uses.
            # Only those known columns are dropped; anything else is rejected below.
            df = df[[c for c in df.columns if c in expected_features or c not in KNOWN_RAW_METADATA_COLUMNS]]
        cols = list(df.columns)
        non_optional = [c for c in cols if c not in optional]
        extra_cols = [c for c in non_optional if c not in expected_features]
        if extra_cols:
            raise ValueError(
                f"Unexpected feature(s) for dataset '{dataset_id}': {extra_cols}. "
                f"Expected {len(expected_features)} features: {expected_features}."
            )
        missing_cols = [c for c in expected_features if c not in non_optional]
        if missing_cols:
            raise ValueError(
                f"Missing required feature(s) for dataset '{dataset_id}' ({len(missing_cols)} missing): {missing_cols}."
            )

        ordered = df[expected_features].copy()

        if input_mode == INPUT_MODE_PRESCALED:
            for col in expected_features:
                if ordered[col].dtype == object or pd.api.types.is_bool_dtype(ordered[col]):
                    if ordered[col].apply(lambda v: isinstance(v, (bool, str))).any():
                        raise ValueError(
                            f"prescaled_processed expects numeric values for '{col}', got non-numeric entries."
                        )
                ordered[col] = pd.to_numeric(ordered[col], errors="raise").astype(np.float32)
            mat = ordered.to_numpy(dtype=np.float32)
            if not np.isfinite(mat).all():
                raise ValueError("Non-finite values (NaN/Inf) are not allowed.")
            return mat

        # raw_dataset or raw_wustl
        if dataset_id == "wustl_ehms" and "Sport" in ordered.columns:
            # Same port rules as the original WUSTL models: whole numbers from 0 to 65535.
            ordered["Sport"] = self.preprocessor._validate_and_normalize_sport(ordered["Sport"])

        if cat_features and encoder is not None:
            for col in cat_features:
                ordered[col] = ordered[col].astype(str).str.strip()
                if ordered[col].eq("").any():
                    raise ValueError(f"Empty categorical value in column '{col}' for dataset '{dataset_id}'.")
            if dataset_id == "wustl_ehms" and "Flgs" in cat_features:
                known_flgs = set(str(x) for x in encoder.categories_[0])
                unknown = sorted(set(ordered["Flgs"]) - known_flgs)
                if unknown:
                    raise ValueError(f"Unknown Flgs value(s): {unknown}")
            ordered[cat_features] = encoder.transform(ordered[cat_features])

        for col in expected_features:
            if ordered[col].apply(lambda v: isinstance(v, bool)).any():
                raise ValueError(f"Boolean value not permitted for feature '{col}'.")
            try:
                ordered[col] = pd.to_numeric(ordered[col], errors="raise").astype(np.float32)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid numeric value in feature '{col}' for '{dataset_id}': {exc}") from exc

        mat = ordered.to_numpy(dtype=np.float32)
        if not np.isfinite(mat).all():
            raise ValueError("Non-finite values (NaN/Inf) are not allowed.")
        if scaler is not None:
            mat = scaler.transform(mat.astype(np.float64)).astype(np.float32)
        return mat

    def _run_model_inference(
        self,
        X_scaled: pd.DataFrame,
        model_id: str,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[int, np.ndarray]]]:
        """Legacy WUSTL Phase 3/4 inference path (exact parity)."""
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

    def _run_multi_dataset_inference(
        self,
        X_mat: np.ndarray,
        model_id: str,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[Dict[int, np.ndarray]]]:
        """Executes inference for binary or multiclass dataset-prefixed models."""
        spec = self._multi_model_specs[model_id]
        task = spec["task_type"]
        num_classes = len(spec["class_names"])

        if model_id in self._multi_centralized:
            booster = self._multi_centralized[model_id]
            raw_prob = np.asarray(booster.predict(X_mat), dtype=np.float64)
            if task == "binary":
                preds = (raw_prob >= ENSEMBLE_DECISION_THRESHOLD).astype(int)
                return preds, raw_prob, None, None
            preds = np.argmax(raw_prob, axis=1).astype(int)
            atk_prob = np.clip(1.0 - raw_prob[:, 0], 0.0, 1.0)
            return preds, atk_prob, raw_prob, None

        boosters = self._multi_federated_boosters[model_id]
        weights = self._multi_federated_weights[model_id]
        client_atk_probs: Dict[int, np.ndarray] = {}

        if task == "binary":
            weighted = np.zeros(len(X_mat), dtype=np.float64)
            for cid, booster in boosters.items():
                p_k = np.asarray(booster.predict(X_mat), dtype=np.float64)
                client_atk_probs[cid] = p_k
                weighted += weights[cid] * p_k
            preds = (weighted >= ENSEMBLE_DECISION_THRESHOLD).astype(int)
            return preds, weighted, None, client_atk_probs

        weighted_multi = np.zeros((len(X_mat), num_classes), dtype=np.float64)
        for cid, booster in boosters.items():
            p_k = np.asarray(booster.predict(X_mat), dtype=np.float64)
            client_atk_probs[cid] = np.clip(1.0 - p_k[:, 0], 0.0, 1.0)
            weighted_multi += weights[cid] * p_k
        preds = np.argmax(weighted_multi, axis=1).astype(int)
        atk_prob = np.clip(1.0 - weighted_multi[:, 0], 0.0, 1.0)
        return preds, atk_prob, weighted_multi, client_atk_probs

    def predict_record(
        self,
        record: Dict[str, Any],
        model_id: str,
        input_mode: str,
    ) -> Dict[str, Any]:
        """Scores a single record using any loaded legacy or dataset-prefixed model."""
        if not isinstance(record, dict):
            raise TypeError(f"predict_record expects a dict, got {type(record).__name__}")
        batch_out = self.predict_batch([record], model_id=model_id, input_mode=input_mode)
        pred_entry = dict(batch_out["predictions"][0])
        pred_entry["model_id"] = batch_out["model_id"]
        pred_entry["input_mode"] = batch_out["input_mode"]
        pred_entry["dataset_id"] = batch_out["dataset_id"]
        pred_entry["task_type"] = batch_out["task_type"]
        pred_entry["inference_latency_ms"] = batch_out["inference_latency_ms"]
        return pred_entry

    def predict_batch(
        self,
        data: Union[List[Dict[str, Any]], pd.DataFrame],
        model_id: str,
        input_mode: str,
    ) -> Dict[str, Any]:
        """Scores a batch of records using strict per-dataset feature validation."""
        mid = self.validate_model_id(model_id)

        if mid in SUPPORTED_MODEL_IDS:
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
                    "class_probabilities": None,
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
                "dataset_id": "wustl_ehms",
                "task_type": "binary",
                "num_samples": n_samples,
                "inference_latency_ms": float(elapsed_ms),
                "latency_ms_per_sample": float(elapsed_ms / n_samples),
                "predictions": records_out,
            }

        # Multi-dataset model path
        spec = self._multi_model_specs[mid]
        did = spec["dataset_id"]
        task = spec["task_type"]
        class_map: Dict[int, str] = spec["class_names"]

        start_t = time.perf_counter()
        X_mat = self._preprocess_multi_dataset(
            data, dataset_id=did, input_mode=input_mode, raw_features=bool(spec.get("raw_features", False))
        )
        preds, atk_probs, class_prob_mat, client_probs = self._run_multi_dataset_inference(X_mat, mid)
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        records_out = []
        sorted_cids = sorted(class_map.keys())
        for idx in range(len(preds)):
            label = int(preds[idx])
            item = {
                "predicted_label": label,
                "predicted_class": class_map.get(label, "Attack" if label > 0 else "Normal"),
                "attack_probability": float(atk_probs[idx]),
                "is_intrusion": bool(label != 0),
                "class_probabilities": (
                    {class_map[c]: float(class_prob_mat[idx, c]) for c in sorted_cids}
                    if class_prob_mat is not None
                    else None
                ),
            }
            if client_probs is not None:
                item["client_probabilities"] = {
                    str(cid): float(client_probs[cid][idx]) for cid in sorted(client_probs.keys())
                }
            records_out.append(item)

        n_samples = len(records_out)
        return {
            "model_id": mid,
            "input_mode": input_mode,
            "dataset_id": did,
            "task_type": task,
            "num_samples": n_samples,
            "inference_latency_ms": float(elapsed_ms),
            "latency_ms_per_sample": float(elapsed_ms / n_samples),
            "predictions": records_out,
        }
