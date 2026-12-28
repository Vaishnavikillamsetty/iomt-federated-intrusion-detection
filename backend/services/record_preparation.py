"""
PURPOSE: Checks new records and changes them into the numbers that a model can read.
         Used for all models with a dataset name in their ID (30 of the 33 models).
WHY:     A wrong or missing value would give a wrong answer without any warning.
         So every problem is reported as an error, and nothing is guessed or filled in.
HOW:     1. check the input mode
         2. keep exactly the features the model knows, in the right order
         3. change text to numbers (for example the flag "e" becomes a code)
         4. scale the numbers, only for the older models that need it

The three input modes:
    raw_wustl            original WUSTL values, extra columns such as addresses are allowed
    raw_dataset          original values of any dataset, only the model's features
    prescaled_processed  values that are already prepared (older models only)

VIVA: What happens if one feature is missing?
      The backend answers with an error (400) and names the missing feature.
"""

from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd

from backend.services.model_loader import LoadedModel
from backend.services.preprocessing_service import (
    INPUT_MODE_PRESCALED,
    INPUT_MODE_RAW,
    KNOWN_RAW_METADATA_COLUMNS,
    KNOWN_TARGET_COLUMNS,
    PreprocessingService,
)

INPUT_MODE_RAW_DATASET = "raw_dataset"
ALL_INPUT_MODES = (INPUT_MODE_RAW, INPUT_MODE_RAW_DATASET, INPUT_MODE_PRESCALED)


def prepare_records(
    data: Union[List[Dict[str, Any]], pd.DataFrame], model: LoadedModel, input_mode: str
) -> np.ndarray:
    """
    PURPOSE: Does all steps above for one or many records.
    INPUT:   data - the records, model - the model that will read them
    OUTPUT:  A table of numbers, one row per record, columns in the order of the model.
    """
    _check_input_mode(model, input_mode)
    table = _keep_model_features(PreprocessingService.to_dataframe(data), model, input_mode)
    if input_mode == INPUT_MODE_PRESCALED:
        return _to_finite_numbers(_check_already_prepared(table))

    table = _text_to_numbers(table, model)
    for feature in table.columns:
        if table[feature].apply(lambda value: isinstance(value, bool)).any():
            raise ValueError(f"Boolean value not permitted for feature '{feature}'.")
        try:
            table[feature] = pd.to_numeric(table[feature], errors="raise").astype(np.float32)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid numeric value in feature '{feature}' for '{model.dataset_id}': {exc}") from exc

    numbers = _to_finite_numbers(table)
    scaler = model.encoder.get("scaler")
    if scaler is not None:
        numbers = scaler.transform(numbers.astype(np.float64)).astype(np.float32)
    return numbers


def _check_input_mode(model: LoadedModel, input_mode: str) -> None:
    """PURPOSE: Stops when the input mode does not fit the model."""
    if input_mode not in ALL_INPUT_MODES:
        raise ValueError(f"Invalid input_mode '{input_mode}'. Must be one of {ALL_INPUT_MODES}.")
    is_wustl = model.dataset_id == "wustl_ehms"
    if input_mode == INPUT_MODE_RAW and not is_wustl:
        raise ValueError(
            f"input_mode '{INPUT_MODE_RAW}' is only valid for WUSTL-EHMS-2020 models; "
            f"use '{INPUT_MODE_RAW_DATASET}' or '{INPUT_MODE_PRESCALED}' for dataset '{model.dataset_id}'."
        )
    if input_mode == INPUT_MODE_PRESCALED and model.needs_raw_values:
        raise ValueError(
            f"input_mode '{INPUT_MODE_PRESCALED}' is not valid for federated LightGBM (fedlgbm) models: "
            f"they were trained on raw feature values. Use "
            f"'{INPUT_MODE_RAW if is_wustl else INPUT_MODE_RAW_DATASET}'."
        )


def _keep_model_features(table: pd.DataFrame, model: LoadedModel, input_mode: str) -> pd.DataFrame:
    """
    PURPOSE: Keeps the features of the model in the right order.
    HOW:     Known extra columns (labels, addresses) are removed.
             An unknown column or a missing feature is an error.
    """
    features = list(model.encoder["features"])
    ignored = set(KNOWN_TARGET_COLUMNS)
    if model.needs_raw_values and input_mode == INPUT_MODE_RAW:
        ignored |= set(KNOWN_RAW_METADATA_COLUMNS)

    unknown = [column for column in table.columns if column not in features and column not in ignored]
    if unknown:
        raise ValueError(
            f"Unexpected feature(s) for dataset '{model.dataset_id}': {unknown}. "
            f"Expected {len(features)} features: {features}."
        )
    missing = [feature for feature in features if feature not in table.columns]
    if missing:
        raise ValueError(
            f"Missing required feature(s) for dataset '{model.dataset_id}' ({len(missing)} missing): {missing}."
        )
    return table[features].copy()


def _text_to_numbers(table: pd.DataFrame, model: LoadedModel) -> pd.DataFrame:
    """
    PURPOSE: Changes the text columns to numbers with the encoder from the training.
    WHY:     A LightGBM tree can compare only numbers.
    """
    is_wustl = model.dataset_id == "wustl_ehms"
    if is_wustl and "Sport" in table.columns:
        table["Sport"] = PreprocessingService.clean_port_column(table["Sport"])

    text_columns = list(model.encoder.get("categorical_features", []))
    encoder = model.encoder.get("categorical_encoder")
    if not text_columns or encoder is None:
        return table

    for column in text_columns:
        table[column] = table[column].astype(str).str.strip()
        if table[column].eq("").any():
            raise ValueError(f"Empty categorical value in column '{column}' for dataset '{model.dataset_id}'.")
    if is_wustl and "Flgs" in text_columns:
        known_flags = {str(flag) for flag in encoder.categories_[0]}
        unknown = sorted(set(table["Flgs"]) - known_flags)
        if unknown:
            raise ValueError(f"Unknown Flgs value(s): {unknown}")
    table[text_columns] = encoder.transform(table[text_columns])
    return table


def _check_already_prepared(table: pd.DataFrame) -> pd.DataFrame:
    """PURPOSE: Values that are already prepared must all be numbers, without text or True/False."""
    for feature in table.columns:
        if table[feature].apply(lambda value: isinstance(value, (bool, str))).any():
            raise ValueError(f"prescaled_processed expects numeric values for '{feature}', got non-numeric entries.")
        table[feature] = pd.to_numeric(table[feature], errors="raise").astype(np.float32)
    return table


def _to_finite_numbers(table: pd.DataFrame) -> np.ndarray:
    """PURPOSE: Gives the table as an array, and stops if a value is empty or infinite."""
    numbers = table.to_numpy(dtype=np.float32)
    if not np.isfinite(numbers).all():
        raise ValueError("Non-finite values (NaN/Inf) are not allowed.")
    return numbers
