"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: First federated method, soft voting. Starts the training and tests the result.
NOW:     In the main method, the server side is flower_app.py and server_trees.py.

Original notes:
IoMT Intrusion Detection System - Federated Server & Orchestrator
Coordinates Flower federated rounds, executes IID and Non-IID experiments,
evaluates global ensembles on the held-out test set, and generates comparative figures.
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
import flwr as fl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / ".mpl_cache"))

from federated_learning.partitioner import IoMTDataPartitioner
from federated_learning.client import IoMTFlowerClient
from federated_learning.strategy import FedSoftVotingStrategy
from federated_learning.ensemble import FederatedEnsembleEvaluator


class MockClientProxy(fl.server.client_proxy.ClientProxy):
    """Concrete proxy implementation for Flower simulated coordination."""
    def get_properties(self, ins): pass
    def get_parameters(self, ins): pass
    def fit(self, ins): pass
    def evaluate(self, ins): pass
    def reconnect(self, ins): pass


class FederatedServerManager:
    def __init__(
        self,
        num_clients: int = 3,
        random_state: int = 42
    ):
        self.num_clients = num_clients
        self.random_state = random_state
        self.partitioner = IoMTDataPartitioner(random_state=random_state)
        self.evaluator = FederatedEnsembleEvaluator()
        self.metrics_dir = PROJECT_ROOT / "results" / "metrics"
        self.figures_dir = PROJECT_ROOT / "results" / "figures"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    def run_federated_cycle(self, partition_type: str = "iid") -> Dict[str, Any]:
        """
        Executes a complete federated training and soft-voting aggregation cycle
        for either 'iid' or 'non_iid' simulated clients.
        """
        print("\n" + "=" * 65)
        print(f"    RUNNING FLOWER FEDERATED CYCLE: {partition_type.upper()} SETUP")
        print("=" * 65)

        strategy = FedSoftVotingStrategy(
            partition_type=partition_type,
            min_fit_clients=self.num_clients,
            min_available_clients=self.num_clients
        )

        # Instantiate simulated IoMT clients
        clients = [
            IoMTFlowerClient(
                client_id=i,
                partition_type=partition_type,
                random_state=self.random_state,
                partitioner=self.partitioner
            )
            for i in range(self.num_clients)
        ]

        # Simulate round fit configuration
        dummy_params = fl.common.ndarrays_to_parameters([])
        config = {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 31}
        fit_ins = fl.common.FitIns(dummy_params, config)

        client_results = []
        total_train_time = 0.0

        for client in clients:
            print(f"[Client {client.client_id}] Training local LightGBM on {client.num_samples:,} samples...")
            start_t = time.time()
            fit_res = client.fit(dummy_params.tensors, config)
            duration = time.time() - start_t
            total_train_time += duration

            # Package as Flower FitRes
            res = fl.common.FitRes(
                status=fl.common.Status(fl.common.Code.OK, "Success"),
                parameters=fl.common.ndarrays_to_parameters(fit_res[0]),
                num_examples=fit_res[1],
                metrics=fit_res[2]
            )
            # Create a mock client proxy
            proxy = MockClientProxy(cid=str(client.client_id))
            client_results.append((proxy, res))

        # Aggregate on Strategy
        print("[Strategy] Aggregating client models and computing sample-based weights...")
        strategy.aggregate_fit(server_round=1, results=client_results, failures=[])

        # Evaluate global ensemble on held-out test set
        eval_results = self.evaluator.evaluate_ensemble(
            client_models=strategy.client_models,
            client_weights=strategy.client_weights,
            ensemble_name=f"Federated_{partition_type.upper()}"
        )

        eval_results["communication_summary"] = strategy.latest_ensemble_summary
        eval_results["total_training_time_sec"] = float(total_train_time)

        # Save metadata to disk
        meta_save_path = PROJECT_ROOT / "models" / "federated" / partition_type / "ensemble_meta.json"
        meta_save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_save_path, "w") as f:
            json.dump({
                "partition_type": partition_type,
                "client_weights": {str(k): float(v) for k, v in strategy.client_weights.items()},
                "client_sample_counts": strategy.client_sample_counts,
                "total_comm_kb": strategy.latest_ensemble_summary.get("total_communication_kb", 0.0)
            }, f, indent=4)

        return eval_results

    def run_all_experiments(self) -> Dict[str, Any]:
        """Runs Centralized Baseline comparison, IID Ensemble, and Non-IID Ensemble."""
        # Load Centralized Baseline
        with open(self.metrics_dir / "baseline_evaluation.json", "r") as f:
            centralized_metrics = json.load(f)

        # Run IID federated cycle
        iid_results = self.run_federated_cycle(partition_type="iid")

        # Run Non-IID federated cycle
        non_iid_results = self.run_federated_cycle(partition_type="non_iid")

        comparison = {
            "Centralized_Baseline": {
                "accuracy": centralized_metrics["accuracy"],
                "precision": centralized_metrics["precision"],
                "recall": centralized_metrics["recall"],
                "f1_score": centralized_metrics["f1_score"],
                "macro_f1": centralized_metrics["macro_f1"],
                "roc_auc": centralized_metrics["roc_auc"],
                "fpr": centralized_metrics["false_positive_rate"],
                "fnr": centralized_metrics["false_negative_rate"],
                "training_time_sec": centralized_metrics.get("training_time_seconds", 4.36),
                "communication_kb": 0.0,
            },
            "Federated_IID_Ensemble": {
                "accuracy": iid_results["accuracy"],
                "precision": iid_results["precision"],
                "recall": iid_results["recall"],
                "f1_score": iid_results["f1_score"],
                "macro_f1": iid_results["macro_f1"],
                "roc_auc": iid_results["roc_auc"],
                "fpr": iid_results["false_positive_rate"],
                "fnr": iid_results["false_negative_rate"],
                "training_time_sec": iid_results["total_training_time_sec"],
                "communication_kb": iid_results["communication_summary"]["total_communication_kb"],
            },
            "Federated_Non_IID_Ensemble": {
                "accuracy": non_iid_results["accuracy"],
                "precision": non_iid_results["precision"],
                "recall": non_iid_results["recall"],
                "f1_score": non_iid_results["f1_score"],
                "macro_f1": non_iid_results["macro_f1"],
                "roc_auc": non_iid_results["roc_auc"],
                "fpr": non_iid_results["false_positive_rate"],
                "fnr": non_iid_results["false_negative_rate"],
                "training_time_sec": non_iid_results["total_training_time_sec"],
                "communication_kb": non_iid_results["communication_summary"]["total_communication_kb"],
            }
        }

        full_output = {
            "comparison": comparison,
            "iid_full_results": iid_results,
            "non_iid_full_results": non_iid_results
        }

        # Save full federated evaluation JSON
        out_path = self.metrics_dir / "federated_evaluation.json"
        with open(out_path, "w") as f:
            json.dump(full_output, f, indent=4)
        print(f"\n[Server] Saved complete federated evaluation results: {out_path}")

        # Generate comparative figure
        self.plot_federated_comparison(comparison)

        print("\n" + "=" * 65)
        print("          SUMMARY COMPARISON (CENTRALIZED VS FEDERATED)")
        print("=" * 65)
        for model_name, m in comparison.items():
            print(f"{model_name:28s} | Acc: {m['accuracy']*100:.2f}% | Recall: {m['recall']*100:.2f}% | F1: {m['f1_score']*100:.2f}% | AUC: {m['roc_auc']:.4f} | Comm: {m['communication_kb']} KB")
        print("=" * 65 + "\n")

        return full_output

    def plot_federated_comparison(self, comparison: Dict[str, Any]):
        """Generates publication-quality comparison chart."""
        sns.set_theme(style="whitegrid", font="sans-serif")
        df_comp = pd.DataFrame(comparison).T.reset_index().rename(columns={"index": "Model"})

        metrics_to_plot = ["accuracy", "recall", "f1_score", "roc_auc"]
        df_melt = df_comp.melt(id_vars=["Model"], value_vars=metrics_to_plot, var_name="Metric", value_name="Score")

        plt.figure(figsize=(10, 5))
        ax = sns.barplot(data=df_melt, x="Model", y="Score", hue="Metric", palette="Blues_r")
        plt.title("Intrusion Detection Performance: Centralized vs Federated Ensembles", fontsize=12, fontweight="bold")
        plt.ylim(0.85, 1.02)
        plt.ylabel("Score", fontsize=10)
        plt.xlabel("Model Architecture", fontsize=10)
        plt.xticks(rotation=10, ha="right")
        plt.legend(title="Metric", loc="lower right")
        plt.tight_layout()

        out_fig = self.figures_dir / "federated_vs_centralized.png"
        plt.savefig(out_fig, dpi=300)
        plt.close()
        print(f"[Server] Saved comparative figure: {out_fig}")


if __name__ == "__main__":
    mgr = FederatedServerManager()
    mgr.run_all_experiments()
