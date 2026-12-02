"""
IoMT Intrusion Detection System - Data Cleaner Module
Cleans whitespace, normalizes port names, and strips data-leakage and zero-variance features.
"""

import sys
from pathlib import Path
from typing import List, Tuple
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Known port alias mapping for network flow analyzers (e.g. argus/bro)
PORT_NAME_MAP = {
    "dircproxy": 57000,
    "fido": 60179,
    "tfido": 60177,
}

# Features that directly leak network topology / device identity
DATA_LEAKAGE_COLUMNS = [
    "SrcAddr",      # Source IP
    "DstAddr",      # Destination IP
    "SrcMac",       # Source MAC
    "DstMac",       # Destination MAC
    "Packet_num",   # Sequential packet collection counter
]

# Zero-variance (constant) features in WUSTL-EHMS-2020
ZERO_VARIANCE_COLUMNS = [
    "Dir",          # Single constant value: '   ->'
    "Dport",        # Single constant destination port: 1111
    "SrcGap",       # Single constant value: 0
    "DstGap",       # Single constant value: 0
    "DIntPktAct",   # Single constant value: 0
    "dMinPktSz",    # Single constant value: 60
    "Trans",        # Single constant value: 1
]


class DataCleaner:
    def __init__(
        self,
        leakage_cols: List[str] = None,
        zero_var_cols: List[str] = None
    ):
        self.leakage_cols = leakage_cols or DATA_LEAKAGE_COLUMNS
        self.zero_var_cols = zero_var_cols or ZERO_VARIANCE_COLUMNS

    def clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
        """Cleans dataframe and returns (cleaned_df, cleaning_metadata)."""
        df = df.copy()

        # 1. Strip whitespace from all string columns
        str_cols = df.select_dtypes(include=["object"]).columns
        for col in str_cols:
            df[col] = df[col].astype(str).str.strip()

        # 2. Normalize 'Sport' (resolve textual service names to integers)
        if "Sport" in df.columns:
            df["Sport"] = df["Sport"].replace(PORT_NAME_MAP)
            df["Sport"] = pd.to_numeric(df["Sport"], errors="coerce")
            # If any unparseable values remain, fill with median port
            if df["Sport"].isnull().any():
                df["Sport"] = df["Sport"].fillna(df["Sport"].median())
            df["Sport"] = df["Sport"].astype(int)

        # 3. Drop data leakage columns
        dropped_leakage = [col for col in self.leakage_cols if col in df.columns]
        df = df.drop(columns=dropped_leakage)

        # 4. Drop zero-variance columns
        dropped_zero_var = [col for col in self.zero_var_cols if col in df.columns]
        df = df.drop(columns=dropped_zero_var)

        metadata = {
            "dropped_leakage_columns": dropped_leakage,
            "dropped_zero_variance_columns": dropped_zero_var,
            "remaining_features_count": df.shape[1],
        }

        print(f"[DataCleaner] Dropped {len(dropped_leakage)} leakage features: {dropped_leakage}")
        print(f"[DataCleaner] Dropped {len(dropped_zero_var)} zero-variance features: {dropped_zero_var}")
        print(f"[DataCleaner] Remaining columns: {df.shape[1]}")

        return df, metadata
