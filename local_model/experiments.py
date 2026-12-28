"""
PURPOSE: Two small extra experiments with the normal LightGBM model:
         1. Is scaling of the features needed?
         2. Do the patient values (heart rate and so on) help, or are network values enough?
RUN:     python local_model/experiments.py
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / ".mpl_cache"))

from data_processing.loader import DataLoader
from data_processing.cleaner import DataCleaner
from data_processing.preprocess import ATTACK_LABEL_MAP


class BaselineExperiments:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.metrics_dir = PROJECT_ROOT / "results" / "metrics"
        self.figures_dir = PROJECT_ROOT / "results" / "figures"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    def run_all(self) -> Dict[str, Any]:
        print("\n" + "=" * 60)
        print("          STARTING COMPARATIVE BASELINE EXPERIMENTS")
        print("=" * 60)

        # Load raw data to generate unscaled vs scaled splits accurately
        raw_df = DataLoader().load_wustl_raw()
        cleaner = DataCleaner()
        cleaned_df, _ = cleaner.clean(raw_df)

        from sklearn.preprocessing import LabelEncoder, StandardScaler
        le = LabelEncoder()
        cleaned_df["Flgs"] = le.fit_transform(cleaned_df["Flgs"].astype(str))
        cleaned_df["Attack_Category_Code"] = cleaned_df["Attack Category"].map(ATTACK_LABEL_MAP)

        target_cols = ["Attack Category", "Label", "Attack_Category_Code"]
        all_features = [c for c in cleaned_df.columns if c not in target_cols]

        biometric_features = ["Temp", "SpO2", "Pulse_Rate", "SYS", "DIA", "Heart_rate", "Resp_Rate", "ST"]
        network_features = [f for f in all_features if f not in biometric_features]

        X_unscaled = cleaned_df[all_features].copy()
        y = cleaned_df["Label"].astype(int).copy()
        y_multi = cleaned_df["Attack_Category_Code"].copy()

        # Split: 80% train, 20% test (the same test rows as in preprocess.py)
        X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
            X_unscaled, y, test_size=0.20, stratify=y_multi, random_state=self.random_state
        )

        # Further split training into train and val for early stopping (80/20 of train)
        X_tr_sub_raw, X_val_raw, y_tr_sub, y_val = train_test_split(
            X_tr_raw, y_tr, test_size=0.20, stratify=y_tr, random_state=self.random_state
        )

        # Create scaled variants
        scaler = StandardScaler()
        scaler.fit(X_tr_sub_raw)

        X_tr_sub_scaled = pd.DataFrame(scaler.transform(X_tr_sub_raw), columns=all_features)
        X_val_scaled = pd.DataFrame(scaler.transform(X_val_raw), columns=all_features)
        X_te_scaled = pd.DataFrame(scaler.transform(X_te_raw), columns=all_features)

        # 5. Session Group-based Robustness Split (Hold out entire attack sessions/blocks)
        block_ids = np.zeros(len(cleaned_df), dtype=int)
        curr_id = 0
        prev_cat = raw_df["Attack Category"].iloc[0]
        count_in_block = 0
        for i in range(len(raw_df)):
            cat = raw_df["Attack Category"].iloc[i]
            count_in_block += 1
            if cat != prev_cat or (cat == "normal" and count_in_block > 100):
                curr_id += 1
                count_in_block = 0
                prev_cat = cat
            block_ids[i] = curr_id

        cleaned_df["Block_ID"] = block_ids
        unique_blocks = np.unique(block_ids)
        np.random.seed(self.random_state)
        test_blocks = np.random.choice(unique_blocks, size=int(0.20 * len(unique_blocks)), replace=False)

        train_mask = ~cleaned_df["Block_ID"].isin(test_blocks)
        test_mask = cleaned_df["Block_ID"].isin(test_blocks)

        X_grp_tr = cleaned_df.loc[train_mask, all_features]
        y_grp_tr = cleaned_df.loc[train_mask, "Label"]
        X_grp_te = cleaned_df.loc[test_mask, all_features]
        y_grp_te = cleaned_df.loc[test_mask, "Label"]

        grp_scaler = StandardScaler()
        X_grp_tr_sc = pd.DataFrame(grp_scaler.fit_transform(X_grp_tr), columns=all_features)
        X_grp_te_sc = pd.DataFrame(grp_scaler.transform(X_grp_te), columns=all_features)

        # Split train into train and val for early stopping
        X_grp_tr_sub, X_grp_val, y_grp_tr_sub, y_grp_val = train_test_split(
            X_grp_tr_sc, y_grp_tr, test_size=0.20, stratify=y_grp_tr, random_state=self.random_state
        )

        experiments = {
            "Scaled (All 31 Features)": {
                "X_tr": X_tr_sub_scaled,
                "y_tr": y_tr_sub,
                "X_val": X_val_scaled,
                "y_val": y_val,
                "X_te": X_te_scaled,
                "y_te": y_te,
                "desc": "Baseline with standardized numerical features."
            },
            "Unscaled (All 31 Features)": {
                "X_tr": X_tr_sub_raw,
                "y_tr": y_tr_sub,
                "X_val": X_val_raw,
                "y_val": y_val,
                "X_te": X_te_raw,
                "y_te": y_te,
                "desc": "Raw unscaled numerical features (testing tree invariance)."
            },
            "Network-Only (23 Features)": {
                "X_tr": X_tr_sub_scaled[network_features],
                "y_tr": y_tr_sub,
                "X_val": X_val_scaled[network_features],
                "y_val": y_val,
                "X_te": X_te_scaled[network_features],
                "y_te": y_te,
                "desc": "Pure network flow features without IoMT patient biometrics."
            },
            "Network + Biometric (31 Features)": {
                "X_tr": X_tr_sub_scaled[all_features],
                "y_tr": y_tr_sub,
                "X_val": X_val_scaled[all_features],
                "y_val": y_val,
                "X_te": X_te_scaled[all_features],
                "y_te": y_te,
                "desc": "Complete feature set (Network + Clinical telemetry)."
            },
            "Session-Group Split (Robustness)": {
                "X_tr": X_grp_tr_sub,
                "y_tr": y_grp_tr_sub,
                "X_val": X_grp_val,
                "y_val": y_grp_val,
                "X_te": X_grp_te_sc,
                "y_te": y_grp_te,
                "desc": "Tests out-of-session generalization by holding out entire temporal attack bursts."
            }
        }

        results = {}
        for exp_name, data in experiments.items():
            print(f"\n--- Running Experiment: {exp_name} ---")
            clf = lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                max_depth=-1,
                feature_fraction=0.85,
                bagging_fraction=0.85,
                bagging_freq=1,
                class_weight="balanced",
                random_state=self.random_state,
                verbose=-1,
                n_jobs=-1
            )
            start_t = time.time()
            clf.fit(
                data["X_tr"], data["y_tr"],
                eval_set=[(data["X_val"], data["y_val"])],
                callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False), lgb.log_evaluation(period=0)]
            )
            fit_time = time.time() - start_t

            y_pred = clf.predict(data["X_te"])
            y_proba = clf.predict_proba(data["X_te"])[:, 1]
            y_test_target = data["y_te"]

            cm = confusion_matrix(y_test_target, y_pred)
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

            acc = accuracy_score(y_test_target, y_pred)
            prec = precision_score(y_test_target, y_pred, zero_division=0)
            rec = recall_score(y_test_target, y_pred, zero_division=0)
            f1 = f1_score(y_test_target, y_pred, zero_division=0)
            roc_auc = roc_auc_score(y_test_target, y_proba)

            results[exp_name] = {
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1_score": float(f1),
                "roc_auc": float(roc_auc),
                "fpr": float(fpr),
                "fnr": float(fnr),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "training_time_sec": float(fit_time),
                "num_features": data["X_tr"].shape[1],
            }

            print(f"Results for {exp_name}:")
            print(f"  Accuracy: {acc*100:.2f}% | Precision: {prec*100:.2f}% | Recall: {rec*100:.2f}% | F1: {f1*100:.2f}% | AUC: {roc_auc:.4f} | FPR: {fpr*100:.3f}%")

        # Save comparative JSON
        comp_file = self.metrics_dir / "comparative_experiments.json"
        with open(comp_file, "w") as f:
            json.dump(results, f, indent=4)
        print(f"\n[Experiments] Saved comparative metrics: {comp_file}")

        # Plot comparative bar chart
        self.plot_comparison(results)
        print("=" * 60 + "\n")
        return results

    def plot_comparison(self, results: Dict[str, Any]):
        sns.set_theme(style="whitegrid", font="sans-serif")
        df_res = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Configuration"})

        # Compare metrics in a grouped bar chart
        metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
        df_melt = df_res.melt(id_vars=["Configuration"], value_vars=metrics_to_plot, var_name="Metric", value_name="Score")

        plt.figure(figsize=(11, 6))
        ax = sns.barplot(data=df_melt, x="Configuration", y="Score", hue="Metric", palette="tab10")
        plt.title("Comparative Experiments: Model Performance Across Configurations", fontsize=13, fontweight="bold")
        plt.ylim(0.85, 1.02)
        plt.ylabel("Score", fontsize=11)
        plt.xlabel("Experimental Setup", fontsize=11)
        plt.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()

        comp_fig = self.figures_dir / "comparative_experiments.png"
        plt.savefig(comp_fig, dpi=300)
        plt.close()
        print(f"[Experiments] Saved comparison figure: {comp_fig}")


if __name__ == "__main__":
    exp = BaselineExperiments()
    exp.run_all()
