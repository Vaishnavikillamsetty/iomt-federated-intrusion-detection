"""
PURPOSE: Prepares WUSTL for the normal (centralized) LightGBM model.
HOW:     read -> clean -> text to numbers -> 80% training and 20% test -> scale -> save
OUTPUT:  dataset/processed/train.csv and test.csv
         models/baseline/preprocessor.joblib (encoder and scaler, used again by the backend)

RUN:     python data_processing/preprocess.py

VIVA: Why do you fit the scaler only on the training part?
      The test part must stay unknown. If its average were used, information would leak
      from the test into the training.
VIVA: What does "stratify" do?
      Training and test get the same share of every attack type.
"""

import sys
import json
from pathlib import Path
from typing import Any, Dict
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.loader import DataLoader
from data_processing.cleaner import DataCleaner


ATTACK_LABEL_MAP = {
    "normal": 0,
    "Spoofing": 1,
    "Data Alteration": 2,
}

REVERSE_ATTACK_MAP = {v: k for k, v in ATTACK_LABEL_MAP.items()}


class Preprocessor:
    """PURPOSE: Runs all preparation steps for WUSTL in the right order."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.loader = DataLoader()
        self.cleaner = DataCleaner()
        self.flgs_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.processed_dir = self.loader.processed_dir
        self.models_dir = self.loader.base_dir / "models" / "baseline"
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def run_pipeline(self) -> Dict[str, Any]:
        """
        PURPOSE: Does all steps from the raw file to the saved training and test files.
        OUTPUT:  A short report with the number of rows and the paths of the files.
        """
        print("\n" + "=" * 60)
        print("          STARTING PREPROCESSING PIPELINE")
        print("=" * 60)

        # 1. Load raw data
        raw_df = self.loader.load_wustl_raw()

        # 2. Clean it: remove address columns and constant columns
        cleaned_df, cleaning_meta = self.cleaner.clean(raw_df)

        # Identify targets
        attack_col = "Attack Category" if "Attack Category" in cleaned_df.columns else "Attack_Category"
        label_col = "Label" if "Label" in cleaned_df.columns else "label"

        # 3. Change text to numbers: the connection flag and the attack type
        if "Flgs" in cleaned_df.columns:
            cleaned_df["Flgs"] = self.flgs_encoder.fit_transform(cleaned_df["Flgs"].astype(str))
            print(f"[Preprocessor] Encoded 'Flgs' categories: {list(self.flgs_encoder.classes_)}")

        cleaned_df["Attack_Category_Code"] = cleaned_df[attack_col].map(ATTACK_LABEL_MAP)
        if cleaned_df["Attack_Category_Code"].isnull().any():
            # An attack type that we do not know gets the number -1
            unmapped = cleaned_df[cleaned_df["Attack_Category_Code"].isnull()][attack_col].unique()
            print(f"[Preprocessor] Warning: Unmapped attack labels found: {unmapped}")
            cleaned_df["Attack_Category_Code"] = cleaned_df["Attack_Category_Code"].fillna(-1)

        # 4. Separate features (X) and targets (y)
        target_cols = [attack_col, label_col, "Attack_Category_Code"]
        feature_cols = [c for c in cleaned_df.columns if c not in target_cols]
        self.feature_columns = feature_cols

        X = cleaned_df[feature_cols].copy()
        y_binary = cleaned_df[label_col].astype(int)
        y_multi = cleaned_df["Attack_Category_Code"].astype(int)

        print(f"[Preprocessor] Final Feature Count: {len(self.feature_columns)}")
        print(f"[Preprocessor] Features: {self.feature_columns}")

        # 5. Stratified Train / Test Split (80% train, 20% test)
        # stratify=y_multi gives both parts the same share of each attack type
        X_train, X_test, y_bin_train, y_bin_test, y_mul_train, y_mul_test = train_test_split(
            X, y_binary, y_multi,
            test_size=0.20,
            stratify=y_multi,
            random_state=self.random_state
        )

        print(f"[Preprocessor] Train samples: {len(X_train):,}, Test samples: {len(X_test):,}")

        # 6. Scale. The scaler learns from the training part only (no data leakage)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Make tables with column names again and add the labels
        train_df = pd.DataFrame(X_train_scaled, columns=self.feature_columns, index=X_train.index)
        train_df["Label"] = y_bin_train
        train_df["Attack_Category_Code"] = y_mul_train
        train_df["Attack_Category"] = train_df["Attack_Category_Code"].map(REVERSE_ATTACK_MAP)

        test_df = pd.DataFrame(X_test_scaled, columns=self.feature_columns, index=X_test.index)
        test_df["Label"] = y_bin_test
        test_df["Attack_Category_Code"] = y_mul_test
        test_df["Attack_Category"] = test_df["Attack_Category_Code"].map(REVERSE_ATTACK_MAP)

        # 7. Save processed datasets to disk
        train_path = self.processed_dir / "train.csv"
        test_path = self.processed_dir / "test.csv"
        feature_names_path = self.processed_dir / "feature_names.json"

        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        with open(feature_names_path, "w") as f:
            json.dump({
                "features": self.feature_columns,
                "num_features": len(self.feature_columns),
                "attack_mapping": ATTACK_LABEL_MAP,
                "reverse_attack_mapping": REVERSE_ATTACK_MAP,
                "flgs_classes": list(self.flgs_encoder.classes_) if hasattr(self.flgs_encoder, "classes_") else [],
            }, f, indent=4)

        # 8. Save the encoder and the scaler. The backend needs the same ones for new records
        preprocessor_artifacts = {
            "scaler": self.scaler,
            "flgs_encoder": self.flgs_encoder,
            "feature_columns": self.feature_columns,
            "attack_mapping": ATTACK_LABEL_MAP,
            "reverse_attack_mapping": REVERSE_ATTACK_MAP,
            "cleaning_metadata": cleaning_meta,
        }
        preprocessor_path = self.models_dir / "preprocessor.joblib"
        joblib.dump(preprocessor_artifacts, preprocessor_path)

        print(f"[Preprocessor] Saved processed train set: {train_path} ({len(train_df):,} rows)")
        print(f"[Preprocessor] Saved processed test set:  {test_path} ({len(test_df):,} rows)")
        print(f"[Preprocessor] Saved preprocessor artifact: {preprocessor_path}")
        print("=" * 60 + "\n")

        return {
            "train_samples": len(train_df),
            "test_samples": len(test_df),
            "features_count": len(self.feature_columns),
            "train_path": str(train_path),
            "test_path": str(test_path),
            "preprocessor_path": str(preprocessor_path),
        }


if __name__ == "__main__":
    preprocessor = Preprocessor()
    preprocessor.run_pipeline()
