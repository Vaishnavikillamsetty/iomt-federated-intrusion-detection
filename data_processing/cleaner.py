"""
PURPOSE: Removes the columns of WUSTL that must not be used for training.
WHY:     1. Addresses: the model would learn "this address is the attacker" and not how an
            attack looks. It would fail with a new attacker.
         2. Constant columns: the value is the same in every row, so nothing can be learned.
HOW:     45 columns - 5 address columns - 7 constant columns - 2 label columns = 31 features.

VIVA: What is data leakage?
      When the model can see something in training that gives away the answer, but that it
      would not have in real life. The attacker's address is an example.
"""

import sys
from pathlib import Path
from typing import List, Tuple
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# The recording tool wrote a name for these three ports. We change it back to the number.
PORT_NAME_MAP = {
    "dircproxy": 57000,
    "fido": 60179,
    "tfido": 60177,
}

# Addresses and a counter. They give away the attacker (data leakage).
DATA_LEAKAGE_COLUMNS = [
    "SrcAddr",      # Source IP
    "DstAddr",      # Destination IP
    "SrcMac",       # Source MAC
    "DstMac",       # Destination MAC
    "Packet_num",   # Sequential packet collection counter
]

# Columns with the same value in every row of WUSTL-EHMS-2020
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
    """PURPOSE: Cleans the WUSTL table before training."""

    def __init__(
        self,
        leakage_cols: List[str] = None,
        zero_var_cols: List[str] = None
    ):
        self.leakage_cols = leakage_cols or DATA_LEAKAGE_COLUMNS
        self.zero_var_cols = zero_var_cols or ZERO_VARIANCE_COLUMNS

    def clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
        """
        PURPOSE: Cleans the raw WUSTL table.
        INPUT:   df - the raw table
        OUTPUT:  the clean table, and a small report of the removed columns
        """
        df = df.copy()

        # 1. Remove spaces around all text values
        str_cols = df.select_dtypes(include=["object"]).columns
        for col in str_cols:
            df[col] = df[col].astype(str).str.strip()

        # 2. Change the source port (Sport) to a number
        if "Sport" in df.columns:
            df["Sport"] = df["Sport"].replace(PORT_NAME_MAP)
            df["Sport"] = pd.to_numeric(df["Sport"], errors="coerce")
            # A port that cannot be read gets the middle value (median) of all ports
            if df["Sport"].isnull().any():
                df["Sport"] = df["Sport"].fillna(df["Sport"].median())
            df["Sport"] = df["Sport"].astype(int)

        # 3. Remove the address columns
        dropped_leakage = [col for col in self.leakage_cols if col in df.columns]
        df = df.drop(columns=dropped_leakage)

        # 4. Remove the constant columns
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
