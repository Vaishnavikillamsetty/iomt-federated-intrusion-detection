"""
PURPOSE: Checks WUSTL records and changes them to numbers, for the three original WUSTL models.
WHY:     A new record must be prepared in exactly the same way as the training records.
HOW:     raw_wustl           - check, change text to numbers, then scale
         prescaled_processed - the values are already scaled, so only check them
         The user must say which one it is. We never guess, because scaling twice gives
         wrong answers.

VIVA: What is scaling?
      Changing all features to a similar size: (value - average) / standard deviation.
      The average comes from the training records only.
VIVA: What do you do with a missing value?
      We refuse the record. We do not fill in 0, because 0 is a real value with a meaning.
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union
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
    """PURPOSE: Prepares WUSTL records with the encoder and scaler saved during training."""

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
        """PURPOSE: Stops if the input mode is not one of the two allowed modes."""
        if not isinstance(input_mode, str) or input_mode not in VALID_INPUT_MODES:
            raise ValueError(
                f"Invalid or unspecified input_mode '{input_mode}'. "
                f"Must explicitly specify one of {VALID_INPUT_MODES}."
            )
        return input_mode

    @staticmethod
    def to_dataframe(data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]) -> pd.DataFrame:
        """PURPOSE: Changes one record, a list of records or a table into a new table."""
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

    def _keep_model_features(
        self,
        df: pd.DataFrame,
        allowed_optional_cols: Iterable[str],
    ) -> pd.DataFrame:
        """PURPOSE: Keeps the 31 features in the right order. Unknown or missing columns are an error."""
        optional_set = set(allowed_optional_cols)
        cols = list(df.columns)

        # Known extra columns (labels, addresses, constant columns) are simply left out.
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

    def _encode_flags(self, series: pd.Series) -> pd.Series:
        """PURPOSE: Changes the connection flag (text) to a number. An unknown flag is an error."""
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

    @staticmethod
    def clean_port_column(series: pd.Series) -> pd.Series:
        """
        PURPOSE: Changes every source port (Sport) to a whole number from 0 to 65535.
        WHY:     The recording tool sometimes writes a name (for example "dircproxy") and not
                 the port number.
        """
        if series.isnull().any():
            raise ValueError("Missing/null values found in column 'Sport'.")
        ports = [PreprocessingService._read_port(value) for value in series.tolist()]
        return pd.Series(ports, index=series.index, dtype=np.float64, name="Sport")

    @staticmethod
    def _read_port(value: Any) -> int:
        """PURPOSE: Reads one port, given as a number, as text or as a known name."""
        if isinstance(value, bool):
            raise ValueError(f"Invalid boolean value in 'Sport': {value}")
        text = str(value).strip()
        try:
            number = float(PORT_NAME_MAP.get(text, text))
        except ValueError as exc:
            raise ValueError(f"Unparseable 'Sport' port value: '{value}'") from exc
        if not np.isfinite(number) or number != int(number):
            raise ValueError(f"Non-integer 'Sport' port value: '{value}'")
        if number < 0 or number > 65535:
            raise ValueError(f"Out-of-range 'Sport' port value: {int(number)} (expected 0..65535)")
        return int(number)

    @staticmethod
    def _check_numbers(df: pd.DataFrame, exclude_cols: Iterable[str] = ()) -> pd.DataFrame:
        """PURPOSE: Every value must be a real number: no text, no True/False, not empty, not infinite."""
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
        PURPOSE: Prepares one or many WUSTL records for the original models.
        INPUT:   data - the records, input_mode - raw_wustl or prescaled_processed
        OUTPUT:  A table with the 31 features, scaled exactly once.
        """
        mode = self.validate_input_mode(input_mode)
        df = self.to_dataframe(data)

        if mode == INPUT_MODE_RAW:
            features = self._keep_model_features(df, KNOWN_RAW_METADATA_COLUMNS)
            features["Flgs"] = self._encode_flags(features["Flgs"])
            features["Sport"] = self.clean_port_column(features["Sport"])
            features = self._check_numbers(features, exclude_cols=("Flgs", "Sport"))
            scaled = self.scaler.transform(features)
            return pd.DataFrame(scaled, columns=self.feature_columns, index=features.index)

        # The values are already scaled, so they are only checked.
        features = self._keep_model_features(df, KNOWN_TARGET_COLUMNS)
        return self._check_numbers(features)
