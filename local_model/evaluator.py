"""
PURPOSE: Tests the normal LightGBM model on the test records and draws the charts.
OUTPUT:  results/metrics/baseline_evaluation.json and the pictures in results/figures/
RUN:     python local_model/evaluator.py
"""

import sys
import os
import time
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / ".mpl_cache"))


class ModelEvaluator:
    def __init__(
        self,
        model_artifact_path: Optional[Path] = None,
        test_data_path: Optional[Path] = None,
        metrics_dir: Optional[Path] = None,
        figures_dir: Optional[Path] = None,
    ):
        self.model_path = model_artifact_path or (PROJECT_ROOT / "models" / "baseline" / "lightgbm_baseline.joblib")
        self.test_path = test_data_path or (PROJECT_ROOT / "dataset" / "processed" / "test.csv")
        self.metrics_dir = metrics_dir or (PROJECT_ROOT / "results" / "metrics")
        self.figures_dir = figures_dir or (PROJECT_ROOT / "results" / "figures")
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    def load_test_data(self, feature_cols: list) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Loads unseen test data."""
        test_df = pd.read_csv(self.test_path)
        X_test = test_df[feature_cols].copy()
        y_test = test_df["Label"].astype(int).copy()
        y_multi = test_df["Attack_Category"].copy() if "Attack_Category" in test_df.columns else None
        return X_test, y_test, y_multi

    def evaluate(
        self,
        model_artifact: Optional[dict] = None,
        export_figures: bool = True,
        output_prefix: str = "baseline"
    ) -> Dict[str, Any]:
        """Runs thorough evaluation on the held-out test set."""
        print("\n" + "=" * 60)
        print(f"       EVALUATING MODEL ON UNSEEN TEST SET ({output_prefix.upper()})")
        print("=" * 60)

        if model_artifact is None:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model artifact not found at: {self.model_path}")
            model_artifact = joblib.load(self.model_path)

        model = model_artifact["model"]
        feature_names = model_artifact["feature_names"]

        X_test, y_test, y_multi = self.load_test_data(feature_names)
        num_test_samples = len(X_test)

        print(f"[Evaluator] Test samples: {num_test_samples:,}")
        print(f"[Evaluator] True class distribution: {dict(y_test.value_counts())}")

        # Measure prediction latency
        start_time = time.time()
        y_pred = model.predict(X_test)
        total_pred_time = time.time() - start_time
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        latency_per_sample_ms = (total_pred_time / num_test_samples) * 1000.0
        throughput_samples_per_sec = num_test_samples / total_pred_time

        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec_bin = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec_bin = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1_bin = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

        prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

        roc_auc = roc_auc_score(y_test, y_pred_proba)
        pr_auc = average_precision_score(y_test, y_pred_proba)

        cm = confusion_matrix(y_test, y_pred)
        # Confusion matrix breakdown: [[TN, FP], [FN, TP]]
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        # Detailed classification report
        cls_rep_dict = classification_report(y_test, y_pred, target_names=["Normal", "Attack"], output_dict=True)
        cls_rep_text = classification_report(y_test, y_pred, target_names=["Normal", "Attack"], digits=4)

        # Feature importances
        importances_gain = model.booster_.feature_importance(importance_type="gain")
        importances_split = model.booster_.feature_importance(importance_type="split")
        feat_imp_df = pd.DataFrame({
            "feature": feature_names,
            "importance_gain": importances_gain,
            "importance_split": importances_split
        }).sort_values(by="importance_gain", ascending=False)

        metrics_summary = {
            "model_name": output_prefix,
            "test_samples": num_test_samples,
            "accuracy": float(acc),
            "precision": float(prec_bin),
            "recall": float(rec_bin),
            "f1_score": float(f1_bin),
            "macro_precision": float(prec_macro),
            "macro_recall": float(rec_macro),
            "macro_f1": float(f1_macro),
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "confusion_matrix": {
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
            },
            "false_positive_rate": float(fpr),
            "false_negative_rate": float(fnr),
            "latency_ms_per_sample": float(latency_per_sample_ms),
            "throughput_samples_sec": float(throughput_samples_per_sec),
            "top_10_features": feat_imp_df.head(10)[["feature", "importance_gain"]].to_dict(orient="records"),
            "classification_report": cls_rep_dict
        }

        # Print clean results table
        print(f"\n{'='*20} PERFORMANCE METRICS {'='*20}")
        print(f"Accuracy:                 {acc * 100:.2f}%")
        print(f"Precision (Attacks):      {prec_bin * 100:.2f}%")
        print(f"Recall (Detection Rate):  {rec_bin * 100:.2f}%")
        print(f"F1-Score:                 {f1_bin * 100:.2f}%")
        print(f"Macro F1-Score:           {f1_macro * 100:.2f}%")
        print(f"ROC-AUC Score:            {roc_auc:.4f}")
        print(f"PR-AUC Score:             {pr_auc:.4f}")
        print(f"False Positive Rate(FPR): {fpr * 100:.3f}% (FP: {fp})")
        print(f"False Negative Rate(FNR): {fnr * 100:.3f}% (FN: {fn})")
        print(f"Inference Latency:        {latency_per_sample_ms:.4f} ms/sample ({throughput_samples_per_sec:,.0f} samples/sec)")
        print(f"\nConfusion Matrix:\n{cm}")
        print(f"\nClassification Report:\n{cls_rep_text}")

        # Save metrics JSON
        out_metrics_file = self.metrics_dir / f"{output_prefix}_evaluation.json"
        with open(out_metrics_file, "w") as f:
            json.dump(metrics_summary, f, indent=4)
        print(f"[Evaluator] Saved evaluation metrics: {out_metrics_file}")

        if export_figures:
            self.generate_figures(
                y_test, y_pred, y_pred_proba, cm, feat_imp_df, roc_auc, pr_auc, output_prefix
            )

        print("=" * 60 + "\n")
        return metrics_summary

    def generate_figures(
        self,
        y_test: pd.Series,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        cm: np.ndarray,
        feat_imp_df: pd.DataFrame,
        roc_auc: float,
        pr_auc: float,
        prefix: str
    ):
        """Generates publication-quality evaluation charts."""
        sns.set_theme(style="whitegrid", font="sans-serif")

        # 1. Confusion Matrix Heatmap
        plt.figure(figsize=(6, 5))
        cm_pct = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        labels = [f"{count}\n({pct:.1f}%)" for count, pct in zip(cm.flatten(), cm_pct.flatten())]
        labels = np.asarray(labels).reshape(2, 2)

        sns.heatmap(
            cm, annot=labels, fmt="", cmap="Blues", cbar=False,
            xticklabels=["Normal (0)", "Attack (1)"],
            yticklabels=["Normal (0)", "Attack (1)"],
            annot_kws={"size": 11, "weight": "bold"}
        )
        plt.title(f"Confusion Matrix ({prefix.title()})", fontsize=12, fontweight="bold")
        plt.xlabel("Predicted Label", fontsize=10)
        plt.ylabel("True Label", fontsize=10)
        plt.tight_layout()
        cm_fig_path = self.figures_dir / f"confusion_matrix_{prefix}.png"
        plt.savefig(cm_fig_path, dpi=300)
        plt.close()
        print(f"[Evaluator] Saved: {cm_fig_path}")

        # 2. ROC Curve
        fpr_vals, tpr_vals, _ = roc_curve(y_test, y_pred_proba)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr_vals, tpr_vals, color="#2563eb", lw=2.5, label=f"LightGBM (AUC = {roc_auc:.4f})")
        plt.plot([0, 1], [0, 1], color="#9ca3af", lw=1.5, linestyle="--", label="Random Chance")
        plt.xlim([-0.01, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate (FPR)", fontsize=10)
        plt.ylabel("True Positive Rate (TPR / Recall)", fontsize=10)
        plt.title(f"ROC Curve ({prefix.title()})", fontsize=12, fontweight="bold")
        plt.legend(loc="lower right")
        plt.tight_layout()
        roc_fig_path = self.figures_dir / f"roc_curve_{prefix}.png"
        plt.savefig(roc_fig_path, dpi=300)
        plt.close()
        print(f"[Evaluator] Saved: {roc_fig_path}")

        # 3. Precision-Recall Curve
        prec_vals, rec_vals, _ = precision_recall_curve(y_test, y_pred_proba)
        plt.figure(figsize=(6, 5))
        plt.plot(rec_vals, prec_vals, color="#059669", lw=2.5, label=f"PR Curve (AP = {pr_auc:.4f})")
        plt.xlabel("Recall", fontsize=10)
        plt.ylabel("Precision", fontsize=10)
        plt.title(f"Precision-Recall Curve ({prefix.title()})", fontsize=12, fontweight="bold")
        plt.legend(loc="lower left")
        plt.tight_layout()
        pr_fig_path = self.figures_dir / f"precision_recall_curve_{prefix}.png"
        plt.savefig(pr_fig_path, dpi=300)
        plt.close()
        print(f"[Evaluator] Saved: {pr_fig_path}")

        # 4. Top 15 Feature Importances (Gain)
        plt.figure(figsize=(9, 6))
        top15 = feat_imp_df.head(15).iloc[::-1]  # Reverse for horizontal bar chart
        colors = ["#2563eb" if "Temp" not in f and "SpO2" not in f and "Pulse" not in f and "SYS" not in f and "DIA" not in f and "Heart" not in f and "Resp" not in f and "ST" not in f else "#10b981" for f in top15["feature"]]
        
        plt.barh(top15["feature"], top15["importance_gain"], color=colors)
        plt.title(f"Top 15 Feature Importances by Gain ({prefix.title()})\n[Blue: Network Flow | Green: IoMT Biometrics]", fontsize=11, fontweight="bold")
        plt.xlabel("Total Gain", fontsize=10)
        plt.tight_layout()
        feat_fig_path = self.figures_dir / f"feature_importance_{prefix}.png"
        plt.savefig(feat_fig_path, dpi=300)
        plt.close()
        print(f"[Evaluator] Saved: {feat_fig_path}")


if __name__ == "__main__":
    evaluator = ModelEvaluator()
    evaluator.evaluate()
