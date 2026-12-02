"""
IoMT Intrusion Detection System - Data Loader Module
Dynamically locates and loads raw IoMT datasets (WUSTL-EHMS-2020 and future CICIoMT2024).
"""

import os
from pathlib import Path
from typing import Optional, Union
import pandas as pd


class DataLoader:
    """Handles discovery and loading of raw datasets without hardcoding fragile paths."""

    def __init__(self, base_dir: Optional[Union[str, Path]] = None):
        if base_dir is None:
            # Default to project root
            self.base_dir = Path(__file__).resolve().parent.parent
        else:
            self.base_dir = Path(base_dir)

        self.raw_dir = self.base_dir / "dataset" / "raw"
        self.processed_dir = self.base_dir / "dataset" / "processed"

    def get_wustl_filepath(self) -> Path:
        """Locates the WUSTL-EHMS-2020 CSV file across known folder naming conventions."""
        candidate_dirs = [
            self.raw_dir / "WUSTL_EHMS_2020",
            self.raw_dir / "WUSTL-EHMS-2020",
            self.raw_dir / "wustl_ehms_2020",
        ]

        for folder in candidate_dirs:
            if folder.exists():
                csv_files = list(folder.glob("*.csv"))
                if csv_files:
                    return csv_files[0]

        raise FileNotFoundError(
            f"WUSTL-EHMS-2020 dataset not found in expected folders: "
            f"{[str(d) for d in candidate_dirs]}. "
            f"Please ensure the CSV is placed in dataset/raw/WUSTL_EHMS_2020/"
        )

    def load_wustl_raw(self) -> pd.DataFrame:
        """Loads and returns the raw WUSTL-EHMS-2020 DataFrame."""
        file_path = self.get_wustl_filepath()
        print(f"[DataLoader] Loading WUSTL-EHMS-2020 dataset from: {file_path}")
        df = pd.read_csv(file_path)
        print(f"[DataLoader] Successfully loaded {len(df):,} records and {df.shape[1]} columns.")
        return df

    def get_ciciomt_dir(self) -> Path:
        """Future-ready hook to locate CICIoMT2024 directory."""
        return self.raw_dir / "CICIoMT2024"
