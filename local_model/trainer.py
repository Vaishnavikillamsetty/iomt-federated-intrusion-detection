"""
PURPOSE: Trains the normal (centralized) LightGBM model on all WUSTL training records together.
WHY:     We need it for comparison: how good is a model without federated learning?
OUTPUT:  models/baseline/lightgbm_baseline.joblib

RUN:     python local_model/trainer.py

VIVA: What does early stopping do?
      It stops adding trees when the validation score does not improve for 25 trees.
      This avoids overfitting (learning the training records by heart).
"""

import sys
import os
import time
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class ModelTrainer:
    """PURPOSE: Trains and saves the normal LightGBM model."""

    def __init__(
        self,
        random_state: int = 42,
        models_dir: Optional[Path] = None,
        metrics_dir: Optional[Path] = None,
    ):
        self.random_state = random_state
        self.models_dir = models_dir or (PROJECT_ROOT / "models" / "baseline")
        self.metrics_dir = metrics_dir or (PROJECT_ROOT / "results" / "metrics")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

    def load_processed_train_data(self) -> Tuple[pd.DataFrame, pd.Series, list]:
        """PURPOSE: Reads train.csv (made by data_processing/preprocess.py). OUTPUT: features, labels, names."""
        train_path = PROJECT_ROOT / "dataset" / "processed" / "train.csv"
        features_meta_path = PROJECT_ROOT / "dataset" / "processed" / "feature_names.json"

        if not train_path.exists():
            raise FileNotFoundError(f"Training dataset not found at: {train_path}")

        train_df = pd.read_csv(train_path)

        with open(features_meta_path, "r") as f:
            meta = json.load(f)
            feature_cols = meta["features"]

        X = train_df[feature_cols].copy()
        y = train_df["Label"].astype(int).copy()

        return X, y, feature_cols

    def train_baseline(
        self,
        val_size: float = 0.20,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        early_stopping_rounds: int = 25,
        features_subset: Optional[list] = None,
        save_model: bool = True,
        model_filename: str = "lightgbm_baseline.joblib"
    ) -> Dict[str, Any]:
        """
        PURPOSE: Trains the model.
        INPUT:   val_size - share of the training rows used to decide when to stop
                 n_estimators - most trees allowed, num_leaves - most leaves per tree
        OUTPUT:  The trained model with its settings. The test records are not used here.
        """
        print("\n" + "=" * 60)
        print("         TRAINING CENTRALIZED LIGHTGBM BASELINE")
        print("=" * 60)

        X, y, feature_cols = self.load_processed_train_data()

        if features_subset is not None:
            feature_cols = [c for c in features_subset if c in X.columns]
            X = X[feature_cols].copy()

        print(f"[Trainer] Total training samples available: {len(X):,}")
        print(f"[Trainer] Features count: {len(feature_cols)}")
        print(f"[Trainer] Target class balance: {dict(y.value_counts())}")

        # Keep 20% of the training rows aside, to see when the model stops improving
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y,
            test_size=val_size,
            stratify=y,
            random_state=self.random_state
        )

        print(f"[Trainer] Train split: {len(X_tr):,} samples | Val split: {len(X_val):,} samples")

        # LightGBM settings. "balanced" gives the rare attack records more weight
        params = {
            "objective": "binary",
            "metric": ["binary_logloss", "auc"],
            "boosting_type": "gbdt",
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "max_depth": -1,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "class_weight": "balanced",
            "random_state": self.random_state,
            "verbose": -1,
            "n_jobs": -1
        }

        clf = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            **params
        )

        callbacks = [
            lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0)
        ]

        # Record training execution time
        start_time = time.time()
        clf.fit(
            X_tr, y_tr,
            eval_set=[(X_tr, y_tr), (X_val, y_val)],
            eval_names=["train", "val"],
            callbacks=callbacks
        )
        training_duration = time.time() - start_time

        best_iteration = clf.best_iteration_ if hasattr(clf, "best_iteration_") else n_estimators
        print(f"[Trainer] Training completed in {training_duration:.3f} seconds.")
        print(f"[Trainer] Best iteration: {best_iteration}")

        # Model artifact payload
        model_artifact = {
            "model": clf,
            "feature_names": feature_cols,
            "params": params,
            "best_iteration": best_iteration,
            "training_time_seconds": training_duration,
            "train_samples": len(X_tr),
            "val_samples": len(X_val),
            "random_state": self.random_state
        }

        if save_model:
            model_path = self.models_dir / model_filename
            joblib.dump(model_artifact, model_path)
            print(f"[Trainer] Model artifact saved to: {model_path}")

        # Save training metadata
        meta = {
            "model_type": "LightGBM Classifier",
            "training_time_seconds": round(training_duration, 4),
            "best_iteration": int(best_iteration),
            "num_features": len(feature_cols),
            "train_samples": len(X_tr),
            "validation_samples": len(X_val),
            "class_weight": "balanced",
            "random_state": self.random_state,
        }
        meta_path = self.metrics_dir / "training_metadata.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=4)

        print("=" * 60 + "\n")
        return model_artifact


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train_baseline()
