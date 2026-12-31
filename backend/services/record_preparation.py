"""
PURPOSE: Checks new records and changes them into the numbers that a model can read.
WHY:     A wrong or missing value would give a wrong answer without any warning.
         So every problem is reported as an error, and nothing is guessed or filled in.
HOW:     1. check the input mode
         2. keep exactly the features the model knows, in the right order
         3. change text to numbers (for example the flag "e" becomes a code)
         4. scale the numbers, only for the comparison models that need it

The two input modes:
    raw_wustl            original WUSTL values, extra columns such as addresses are allowed
    raw_dataset          original values of any dataset, only the model's features

VIVA: What happens if one feature is missing?
      The backend answers with an error (400) and names the missing feature.
"""

from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd

from backend.services.model_loader import LoadedModel
from data_processing.cleaner import DATA_LEAKAGE_COLUMNS, PORT_NAME_MAP, ZERO_VARIANCE_COLUMNS

INPUT_MODE_RAW = "raw_wustl"
INPUT_MODE_RAW_DATASET = "raw_dataset"
ALL_INPUT_MODES = (INPUT_MODE_RAW, INPUT_MODE_RAW_DATASET)

# These columns may be in a record, but no model uses them. They are left out.
KNOWN_TARGET_COLUMNS = {"Label", "Attack_Category_Code", "Attack_Category"}
KNOWN_RAW_METADATA_COLUMNS = (
    set(DATA_LEAKAGE_COLUMNS) | set(ZERO_VARIANCE_COLUMNS) | {"Attack Category", "Attack_Category_Code", "label"}
)


def prepare_records(
    data: Union[List[Dict[str, Any]], pd.DataFrame], model: LoadedModel, input_mode: str
) -> np.ndarray:
    """
    PURPOSE: Does all steps above for one or many records.
    INPUT:   data - the records, model - the model that will read them
    OUTPUT:  A table of numbers, one row per record, columns in the order of the model.
    """
    _check_input_mode(model, input_mode)
    table = _keep_model_features(_to_table(data), model, input_mode)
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


def _to_table(data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]) -> pd.DataFrame:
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


def _check_input_mode(model: LoadedModel, input_mode: str) -> None:
    """PURPOSE: Stops when the input mode does not fit the model."""
    if input_mode not in ALL_INPUT_MODES:
        raise ValueError(f"Invalid input_mode '{input_mode}'. Must be one of {ALL_INPUT_MODES}.")
    is_wustl = model.dataset_id == "wustl_ehms"
    if input_mode == INPUT_MODE_RAW and not is_wustl:
        raise ValueError(
            f"input_mode '{INPUT_MODE_RAW}' is only valid for WUSTL-EHMS-2020 models; "
            f"use '{INPUT_MODE_RAW_DATASET}' for dataset '{model.dataset_id}'."
        )


def _keep_model_features(table: pd.DataFrame, model: LoadedModel, input_mode: str) -> pd.DataFrame:
    """
    PURPOSE: Keeps the features of the model in the right order.
    HOW:     Known extra columns (labels, addresses) are removed.
             An unknown column or a missing feature is an error.
    """
    features = list(model.encoder["features"])
    ignored = set(KNOWN_TARGET_COLUMNS)
    if input_mode == INPUT_MODE_RAW:
        ignored |= KNOWN_RAW_METADATA_COLUMNS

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
        table["Sport"] = _clean_ports(table["Sport"])

    text_columns = list(model.encoder.get("categorical_features", []))
    encoder = model.encoder.get("categorical_encoder")
    if not text_columns or encoder is None:
        return table

    for column in text_columns:
        if not table[column].map(_is_text_or_number).all():
            raise ValueError(f"Missing or invalid value in column '{column}' for dataset '{model.dataset_id}'.")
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


def _is_text_or_number(value: Any) -> bool:
    """PURPOSE: False for an empty value, true/false, a list or an object. str() would accept them all."""
    return isinstance(value, (str, int, float, np.number)) and not isinstance(value, bool) and not pd.isna(value)


def _clean_ports(series: pd.Series) -> pd.Series:
    """
    PURPOSE: Changes every source port (Sport) to a whole number from 0 to 65535.
    WHY:     The recording tool sometimes writes a name (for example "dircproxy") and not
             the port number.
    """
    if series.isnull().any():
        raise ValueError("Missing/null values found in column 'Sport'.")
    ports = [_read_port(value) for value in series.tolist()]
    return pd.Series(ports, index=series.index, dtype=np.float64, name="Sport")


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


def _to_finite_numbers(table: pd.DataFrame) -> np.ndarray:
    """PURPOSE: Gives the table as an array, and stops if a value is empty or infinite."""
    numbers = table.to_numpy(dtype=np.float32)
    if not np.isfinite(numbers).all():
        raise ValueError("Non-finite values (NaN/Inf) are not allowed.")
    return numbers
