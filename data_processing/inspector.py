"""
PURPOSE: Looks at the raw WUSTL file and makes a report: missing values, constant columns, charts.
WHY:     It was used once at the start, to decide which columns must be removed (see cleaner.py).
"""

import sys
import os
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Cache matplotlib config locally to avoid permission warnings on Windows
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / ".mpl_cache"))

import json
from typing import Dict, Any
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from data_processing.loader import DataLoader


class DatasetInspector:
    def __init__(self, data_loader: DataLoader = None):
        self.loader = data_loader or DataLoader()
        self.figures_dir = self.loader.base_dir / "results" / "figures"
        self.metrics_dir = self.loader.base_dir / "results" / "metrics"
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

    def inspect(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Comprehensive inspection of the raw dataset."""
        print("\n" + "=" * 60)
        print("           WUSTL-EHMS-2020 DATASET INSPECTION")
        print("=" * 60)

        num_rows, num_cols = df.shape
        missing_counts = df.isnull().sum()
        total_missing = int(missing_counts.sum())
        duplicate_count = int(df.duplicated().sum())

        attack_col = "Attack Category" if "Attack Category" in df.columns else "Attack_Category"
        label_col = "Label" if "Label" in df.columns else "label"

        attack_counts = df[attack_col].value_counts().to_dict()
        label_counts = df[label_col].value_counts().to_dict()

        # Group columns by data type
        numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

        # Identify potential data leakage columns
        leakage_candidates = ["SrcAddr", "DstAddr", "SrcMac", "DstMac", "Packet_num"]
        detected_leakage = [col for col in leakage_candidates if col in df.columns]

        # Constant (zero-variance) columns
        constant_cols = [col for col in df.columns if df[col].nunique() <= 1]

        summary = {
            "total_samples": num_rows,
            "total_columns": num_cols,
            "missing_values": total_missing,
            "duplicate_records": duplicate_count,
            "numerical_features_count": len(numerical_cols),
            "categorical_features_count": len(categorical_cols),
            "categorical_features": categorical_cols,
            "attack_distribution": {str(k): int(v) for k, v in attack_counts.items()},
            "binary_distribution": {str(k): int(v) for k, v in label_counts.items()},
            "potential_leakage_features": detected_leakage,
            "constant_features": constant_cols,
        }

        print(f"Total Records: {num_rows:,}")
        print(f"Total Columns: {num_cols}")
        print(f"Missing Values: {total_missing}")
        print(f"Duplicate Rows: {duplicate_count}")
        print(f"\nAttack Distribution:")
        for category, count in attack_counts.items():
            pct = (count / num_rows) * 100
            print(f"  - {category}: {count:,} ({pct:.2f}%)")

        print(f"\nBinary Target Balance (0 = Normal, 1 = Attack):")
        for label, count in label_counts.items():
            pct = (count / num_rows) * 100
            print(f"  - Class {label}: {count:,} ({pct:.2f}%)")

        print(f"\nPotential Data Leakage Identifiers: {detected_leakage}")
        print(f"Zero-Variance (Constant) Features: {constant_cols}")
        print("=" * 60 + "\n")

        # Save summary JSON
        summary_path = self.metrics_dir / "dataset_inspection_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=4)
        print(f"[DatasetInspector] Inspection summary saved to: {summary_path}")

        return summary

    def generate_visualizations(self, df: pd.DataFrame):
        """Generates publication-quality figures for documentation and dashboard."""
        sns.set_theme(style="whitegrid", font="sans-serif")

        attack_col = "Attack Category" if "Attack Category" in df.columns else "Attack_Category"
        label_col = "Label" if "Label" in df.columns else "label"

        # 1. Attack Category Distribution
        plt.figure(figsize=(8, 5))
        counts = df[attack_col].value_counts()
        colors = ["#10b981", "#ef4444", "#f59e0b"]
        ax = sns.barplot(x=counts.index, y=counts.values, palette=colors)
        plt.title("WUSTL-EHMS-2020: Traffic & Attack Class Distribution", fontsize=13, fontweight="bold")
        plt.xlabel("Category", fontsize=11)
        plt.ylabel("Number of Packets", fontsize=11)

        for p in ax.patches:
            height = p.get_height()
            percentage = 100 * height / len(df)
            ax.annotate(f"{int(height):,}\n({percentage:.1f}%)",
                        (p.get_x() + p.get_width() / 2., height / 2),
                        ha="center", va="center", color="white" if height > 1500 else "black",
                        fontweight="bold", fontsize=10)

        plt.tight_layout()
        fig1_path = self.figures_dir / "attack_distribution.png"
        plt.savefig(fig1_path, dpi=300)
        plt.close()
        print(f"[DatasetInspector] Generated: {fig1_path}")

        # 2. IoMT Biometric Vitals by Traffic Type
        biometric_cols = ["Heart_rate", "SpO2", "Temp", "SYS", "DIA"]
        available_vitals = [c for c in biometric_cols if c in df.columns]

        if available_vitals:
            plt.figure(figsize=(12, 6))
            melted_vitals = df.melt(id_vars=[attack_col], value_vars=available_vitals,
                                    var_name="Biometric_Vital", value_name="Measured_Value")
            sns.boxplot(data=melted_vitals, x="Biometric_Vital", y="Measured_Value", hue=attack_col,
                        palette={"normal": "#10b981", "Spoofing": "#ef4444", "Data Alteration": "#f59e0b"})
            plt.title("IoMT Biometric Telemetry Distribution: Normal vs Attacks", fontsize=13, fontweight="bold")
            plt.xlabel("Biometric Metric", fontsize=11)
            plt.ylabel("Sensor Reading", fontsize=11)
            plt.legend(title="Traffic Class")
            plt.tight_layout()
            fig2_path = self.figures_dir / "biometric_vitals_distribution.png"
            plt.savefig(fig2_path, dpi=300)
            plt.close()
            print(f"[DatasetInspector] Generated: {fig2_path}")


if __name__ == "__main__":
    loader = DataLoader()
    raw_df = loader.load_wustl_raw()
    inspector = DatasetInspector(loader)
    inspector.inspect(raw_df)
    inspector.generate_visualizations(raw_df)
