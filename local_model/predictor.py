"""
OLD FILE: This helper is not used by the website or by any other file.
WHY it is kept: it shows the first version of our prediction code.
WHY it was replaced: it fills a missing feature with 0, which can give a wrong answer.
         The backend (backend/services/model_service.py) refuses such a record instead.
"""

import sys
from pathlib import Path
from typing import Dict, Any, Union, List
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.cleaner import DataCleaner


class IntrusionPredictor:
    def __init__(
        self,
        model_path: Union[str, Path] = None,
        preprocessor_path: Union[str, Path] = None
    ):
        self.model_path = Path(model_path) if model_path else (PROJECT_ROOT / "models" / "baseline" / "lightgbm_baseline.joblib")
        self.preprocessor_path = Path(preprocessor_path) if preprocessor_path else (PROJECT_ROOT / "models" / "baseline" / "preprocessor.joblib")

        self.cleaner = DataCleaner()
        self.model_artifact = None
        self.preprocessor_artifact = None
        self._load_artifacts()

    def _load_artifacts(self):
        """Loads fitted preprocessing pipeline and trained LightGBM model."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Trained model not found at: {self.model_path}")
        if not self.preprocessor_path.exists():
            raise FileNotFoundError(f"Preprocessor artifact not found at: {self.preprocessor_path}")

        self.model_artifact = joblib.load(self.model_path)
        self.preprocessor_artifact = joblib.load(self.preprocessor_path)

        self.model = self.model_artifact["model"]
        self.feature_columns = self.model_artifact["feature_names"]
        self.scaler = self.preprocessor_artifact["scaler"]
        self.flgs_encoder = self.preprocessor_artifact["flgs_encoder"]

    def predict_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Predicts single packet record."""
        df = pd.DataFrame([record])
        results = self.predict_batch(df)
        return results[0]

    def predict_batch(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Processes and predicts a batch dataframe."""
        cleaned_df, _ = self.cleaner.clean(df)

        # Handle 'Flgs' encoding
        if "Flgs" in cleaned_df.columns:
            # Handle unknown flags gracefully by mapping known classes or fallback to 0
            known_classes = set(self.flgs_encoder.classes_)
            cleaned_df["Flgs"] = cleaned_df["Flgs"].apply(lambda x: x if x in known_classes else self.flgs_encoder.classes_[0])
            cleaned_df["Flgs"] = self.flgs_encoder.transform(cleaned_df["Flgs"].astype(str))

        # Ensure all required features are present
        for col in self.feature_columns:
            if col not in cleaned_df.columns:
                cleaned_df[col] = 0.0

        X = cleaned_df[self.feature_columns].copy()
        X_scaled = pd.DataFrame(self.scaler.transform(X), columns=self.feature_columns)

        preds = self.model.predict(X_scaled)
        probas = self.model.predict_proba(X_scaled)[:, 1]

        output = []
        for i in range(len(preds)):
            pred_label = int(preds[i])
            conf = float(probas[i]) if pred_label == 1 else float(1.0 - probas[i])
            output.append({
                "prediction": "Attack" if pred_label == 1 else "Normal",
                "label": pred_label,
                "confidence": round(conf, 4),
                "attack_probability": round(float(probas[i]), 4),
                "is_intrusion": bool(pred_label == 1)
            })

        return output
