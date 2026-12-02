"""
IoMT Intrusion Detection System - Unified Preprocessing Service (Phase 6, Step 1)
Enforces strict separation between raw telemetry ('raw_wustl') and already-scaled
matrices ('prescaled_processed') to prevent double scaling, silent zero-padding,
and silent categorical fallbacks.
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd

from data_processing.cleaner import (
    DATA_LEAKAGE_COLUMNS,
    PORT_NAME_MAP,
    ZERO_VARIANCE_COLUMNS,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

INPUT_MODE_RAW = "raw_wustl"
INPUT_MODE_PRESCALED = "prescaled_processed"
VALID_INPUT_MODES = (INPUT_MODE_RAW, INPUT_MODE_PRESCALED)

KNOWN_RAW_METADATA_COLUMNS = frozenset(
    list(DATA_LEAKAGE_COLUMNS)
    + list(ZERO_VARIANCE_COLUMNS)
    + ["Attack Category", "Attack_Category", "Attack_Category_Code", "Label", "label"]
)
KNOWN_TARGET_COLUMNS = frozenset(["Label", "Attack_Category_Code", "Attack_Category"])


class PreprocessingService:
    """Validates and prepares WUSTL-EHMS-2020 inputs for model inference."""

    def __init__(
        self,
        preprocessor_path: Optional[Path] = None,
        feature_names_path: Optional[Path] = None,
    ):
        self.preprocessor_path = Path(preprocessor_path) if preprocessor_path else (
            PROJECT_ROOT / "models" / "baseline" / "preprocessor.joblib"
        )
        self.feature_names_path = Path(feature_names_path) if feature_names_path else (
            PROJECT_ROOT / "dataset" / "processed" / "feature_names.json"
        )

        if not self.preprocessor_path.exists():
            raise FileNotFoundError(f"Preprocessor artifact not found: {self.preprocessor_path}")
        if not self.feature_names_path.exists():
            raise FileNotFoundError(f"Feature metadata not found: {self.feature_names_path}")

        artifact = joblib.load(self.preprocessor_path)
        with open(self.feature_names_path, "r") as f:
            feature_meta = json.load(f)

        self.scaler = artifact["scaler"]
        self.flgs_encoder = artifact["flgs_encoder"]
        self.feature_columns: List[str] = list(feature_meta["features"])
        self.known_flgs_classes = set(str(c) for c in self.flgs_encoder.classes_)

        if list(artifact["feature_columns"]) != self.feature_columns:
            raise ValueError(
                "Feature column mismatch between preprocessor.joblib and feature_names.json"
            )
        if len(self.feature_columns) != 31:
            raise ValueError(f"Expected 31 WUSTL features, found {len(self.feature_columns)}")

    @staticmethod
    def validate_input_mode(input_mode: str) -> str:
        """Requires an explicit, valid input_mode; never guesses."""
        if not isinstance(input_mode, str) or input_mode not in VALID_INPUT_MODES:
            raise ValueError(
                f"Invalid or unspecified input_mode '{input_mode}'. "
                f"Must explicitly specify one of {VALID_INPUT_MODES}."
            )
        return input_mode

    @staticmethod
    def _to_dataframe(data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]) -> pd.DataFrame:
        """Converts single dict, list of dicts, or DataFrame into a defensive copy DataFrame."""
        if isinstance(data, pd.DataFrame):
            if len(data) == 0:
                raise ValueError("Input DataFrame cannot be empty.")
            return data.copy()
        if isinstance(data, dict):
            if not data:
                raise ValueError("Input record dictionary cannot be empty.")
            return pd.DataFrame([data])
        if isinstance(data, list):
            if not data or not all(isinstance(item, dict) for item in data):
                raise ValueError("Batch list input must be a non-empty list of feature dicts.")
            return pd.DataFrame(data)
        raise TypeError(f"Unsupported input type: {type(data).__name__}")

    def _check_missing_and_extra_columns(
        self,
        df: pd.DataFrame,
        allowed_optional_cols: Iterable[str],
    ) -> pd.DataFrame:
        """Rejects any missing required features or unknown/extraneous feature columns."""
        optional_set = set(allowed_optional_cols)
        cols = list(df.columns)

        # Strip only explicitly recognized non-feature columns (leakage/constant/targets)
        keep_or_check = [c for c in cols if c not in optional_set]

        extra_cols = [c for c in keep_or_check if c not in self.feature_columns]
        if extra_cols:
            raise ValueError(
                f"Invalid/unrecognized feature column(s): {extra_cols}. "
                f"Inputs must conform strictly to the 31 WUSTL features."
            )

        missing_cols = [c for c in self.feature_columns if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required feature column(s): {missing_cols}. "
                f"Silent zero-padding is disabled."
            )

        return df[self.feature_columns].copy()

    def _validate_and_encode_flgs(self, series: pd.Series) -> pd.Series:
        """Validates 'Flgs' strings strictly against known classes without silent fallback."""
        if series.isnull().any():
            raise ValueError("Missing/null values found in categorical column 'Flgs'.")
        cleaned = series.astype(str).str.strip()
        unknown = sorted(set(cleaned.unique()) - self.known_flgs_classes)
        if unknown:
            raise ValueError(
                f"Unknown 'Flgs' categorical value(s): {unknown}. "
                f"Allowed values: {sorted(self.known_flgs_classes)}."
            )
        return pd.Series(
            self.flgs_encoder.transform(cleaned).astype(np.float64),
            index=series.index,
            name="Flgs",
        )

    def _validate_and_normalize_sport(self, series: pd.Series) -> pd.Series:
        """
        Safely maps known port aliases (dircproxy/fido/tfido) and parses integer ports
        for single-record or batch inputs without median NaN imputation.
        """
        if series.isnull().any():
            raise ValueError("Missing/null values found in column 'Sport'.")

        def _parse_single_port(val: Any) -> int:
            if isinstance(val, bool):
                raise ValueError(f"Invalid boolean value in 'Sport': {val}")
            if isinstance(val, (int, np.integer)):
                port = int(val)
            elif isinstance(val, (float, np.floating)):
                if not np.isfinite(val) or float(val) != int(val):
                    raise ValueError(f"Non-integer float value in 'Sport': {val}")
                port = int(val)
            else:
                s = str(val).strip()
                if s in PORT_NAME_MAP:
                    port = int(PORT_NAME_MAP[s])
                else:
                    try:
                        f_val = float(s)
                    except ValueError as exc:
                        raise ValueError(f"Unparseable 'Sport' port value: '{val}'") from exc
                    if not np.isfinite(f_val) or f_val != int(f_val):
                        raise ValueError(f"Non-integer 'Sport' port value: '{val}'")
                    port = int(f_val)

            if port < 0 or port > 65535:
                raise ValueError(f"Out-of-range 'Sport' port value: {port} (expected 0..65535)")
            return port

        parsed = [_parse_single_port(v) for v in series.tolist()]
        return pd.Series(parsed, index=series.index, dtype=np.float64, name="Sport")

    @staticmethod
    def _coerce_strict_numeric(df: pd.DataFrame, exclude_cols: Iterable[str] = ()) -> pd.DataFrame:
        """Validates numeric types, rejects booleans/non-numeric strings and NaN/Inf."""
        excluded = set(exclude_cols)
        out = df.copy()
        for col in out.columns:
            if col in excluded:
                continue
            col_series = out[col]
            if col_series.dtype == bool or any(isinstance(v, bool) for v in col_series.tolist()):
                raise ValueError(f"Boolean values are not permitted in numeric feature '{col}'.")
            if col_series.isnull().any():
                raise ValueError(f"Missing/NaN values found in numeric feature '{col}'.")
            try:
                numeric = pd.to_numeric(col_series, errors="raise").astype(np.float64)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Non-numeric value encountered in feature '{col}': {exc}") from exc
            if not np.all(np.isfinite(numeric.to_numpy())):
                raise ValueError(f"Non-finite (NaN/Inf) value encountered in feature '{col}'.")
            out[col] = numeric
        return out

    def preprocess(
        self,
        data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
        input_mode: str,
    ) -> pd.DataFrame:
        """
        Preprocesses input according to explicit input_mode:
        - 'raw_wustl': validates & cleans raw telemetry, encodes 'Flgs' & 'Sport',
          and applies fitted StandardScaler exactly once.
        - 'prescaled_processed': validates feature names, ordering, finite numeric values,
          and returns the 31-feature DataFrame WITHOUT re-applying the scaler.
        """
        mode = self.validate_input_mode(input_mode)
        df = self._to_dataframe(data)

        if mode == INPUT_MODE_RAW:
            feat_df = self._check_missing_and_extra_columns(df, KNOWN_RAW_METADATA_COLUMNS)
            feat_df["Flgs"] = self._validate_and_encode_flgs(feat_df["Flgs"])
            feat_df["Sport"] = self._validate_and_normalize_sport(feat_df["Sport"])
            feat_df = self._coerce_strict_numeric(feat_df, exclude_cols=("Flgs", "Sport"))
            feat_df = feat_df[self.feature_columns]

            scaled_arr = self.scaler.transform(feat_df)
            return pd.DataFrame(scaled_arr, columns=self.feature_columns, index=feat_df.index)

        # mode == INPUT_MODE_PRESCALED
        feat_df = self._check_missing_and_extra_columns(df, KNOWN_TARGET_COLUMNS)
        feat_df = self._coerce_strict_numeric(feat_df)
        feat_df = feat_df[self.feature_columns]
        return feat_df
