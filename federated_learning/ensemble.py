"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: First federated method, soft voting. Tests the weighted average of the gateway models.
NOW:     In the main method, testing is done by evaluate_model in tree_model.py.

Original notes:
IoMT Intrusion Detection System - Federated Ensemble Evaluator
Evaluates the client-weighted soft-voting global ensemble on the held-out WUSTL test set.
Computes comprehensive metrics for the global ensemble and individual client models.
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class FederatedEnsembleEvaluator:
    def __init__(
        self,
        test_path: Optional[Path] = None,
        feature_names_path: Optional[Path] = None
    ):
        self.test_path = test_path or (PROJECT_ROOT / "dataset" / "processed" / "test.csv")
        self.feature_names_path = feature_names_path or (PROJECT_ROOT / "dataset" / "processed" / "feature_names.json")

        if not self.test_path.exists():
            raise FileNotFoundError(f"Test dataset not found at: {self.test_path}")

        self.df_test = pd.read_csv(self.test_path)
        with open(self.feature_names_path, "r") as f:
            meta = json.load(f)
            self.feature_columns = meta["features"]

        self.X_test = self.df_test[self.feature_columns].copy()
        self.y_test = self.df_test["Label"].astype(int).copy()

    def evaluate_client_standalone(self, booster: lgb.Booster, client_id: int) -> Dict[str, Any]:
        """Evaluates an individual client's model standalone on the test set."""
        start_t = time.time()
        # LightGBM booster.predict returns probability of positive class for binary objective
        y_prob = booster.predict(self.X_test)
        pred_time = time.time() - start_t

        y_pred = (y_prob >= 0.5).astype(int)

        cm = confusion_matrix(self.y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

        return {
            "client_id": client_id,
            "accuracy": float(accuracy_score(self.y_test, y_pred)),
            "precision": float(precision_score(self.y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(self.y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(self.y_test, y_pred, zero_division=0)),
            "macro_f1": float(f1_score(self.y_test, y_pred, average="macro", zero_division=0)),
            "roc_auc": float(roc_auc_score(self.y_test, y_prob)),
            "fpr": fpr,
            "fnr": fnr,
            "latency_ms_per_sample": float((pred_time / len(self.X_test)) * 1000.0)
        }

    def evaluate_ensemble(
        self,
        client_models: Dict[int, lgb.Booster],
        client_weights: Dict[int, float],
        ensemble_name: str = "IID"
    ) -> Dict[str, Any]:
        """
        Computes sample-weighted soft-voting probability aggregation:
        P_global(y=1|x) = sum(w_k * P_k(y=1|x))
        """
        num_test = len(self.X_test)
        print(f"\n--- Evaluating Global Federated Ensemble ({ensemble_name}) ---")
        print(f"Test samples: {num_test:,} | Participating Clients: {len(client_models)}")

        # Verify weights sum to 1.0 (normalize if slight floating point discrepancy)
        total_w = sum(client_weights.values())
        norm_weights = {cid: w / total_w for cid, w in client_weights.items()}

        per_client_results = {}
        weighted_probs = np.zeros(num_test, dtype=np.float64)

        start_total = time.time()
        for cid, booster in client_models.items():
            w = norm_weights[cid]
            # Standalone evaluation
            per_client_results[cid] = self.evaluate_client_standalone(booster, cid)

            # Probabilities for ensemble
            client_prob = booster.predict(self.X_test)
            weighted_probs += w * client_prob

        total_eval_time = time.time() - start_total
        latency_per_sample = (total_eval_time / num_test) * 1000.0

        # Global predictions thresholded at 0.5
        global_pred = (weighted_probs >= 0.5).astype(int)

        cm = confusion_matrix(self.y_test, global_pred)
        tn, fp, fn, tp = cm.ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

        acc = float(accuracy_score(self.y_test, global_pred))
        prec = float(precision_score(self.y_test, global_pred, zero_division=0))
        rec = float(recall_score(self.y_test, global_pred, zero_division=0))
        f1 = float(f1_score(self.y_test, global_pred, zero_division=0))
        macro_f1 = float(f1_score(self.y_test, global_pred, average="macro", zero_division=0))
        roc_auc = float(roc_auc_score(self.y_test, weighted_probs))

        cls_rep = classification_report(self.y_test, global_pred, target_names=["Normal", "Attack"], output_dict=True)

        results = {
            "ensemble_name": ensemble_name,
            "test_samples": num_test,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "macro_f1": macro_f1,
            "roc_auc": roc_auc,
            "false_positive_rate": fpr,
            "false_negative_rate": fnr,
            "confusion_matrix": {
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
            },
            "latency_ms_per_sample": latency_per_sample,
            "client_weights": {str(k): float(v) for k, v in norm_weights.items()},
            "per_client_metrics": per_client_results,
            "classification_report": cls_rep
        }

        print(f"Accuracy:        {acc * 100:.2f}%")
        print(f"Precision:       {prec * 100:.2f}%")
        print(f"Recall:          {rec * 100:.2f}%")
        print(f"Attack F1-Score: {f1 * 100:.2f}%")
        print(f"Macro F1-Score:  {macro_f1 * 100:.2f}%")
        print(f"ROC-AUC:         {roc_auc:.4f}")
        print(f"FPR:             {fpr * 100:.3f}% (FP: {fp})")
        print(f"FNR:             {fnr * 100:.3f}% (FN: {fn})")
        print(f"Latency:         {latency_per_sample:.4f} ms/sample")

        return results
