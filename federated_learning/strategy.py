"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: First federated method, soft voting. The server collects the gateway models and their weights.
NOW:     In the main method, the server rules are in FedLGBMStrategy in flower_app.py.

Original notes:
IoMT Intrusion Detection System - Federated Soft-Voting Strategy
Custom Flower strategy that collects local LightGBM model strings and sample counts,
computes sample-based weights, and constructs a global soft-voting ensemble.
Does NOT perform naive FedAvg or split-threshold averaging.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional, Union
import numpy as np
import lightgbm as lgb
import flwr as fl
from flwr.common import (
    Parameters,
    Scalar,
    FitRes,
    EvaluateRes,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class FedSoftVotingStrategy(fl.server.strategy.Strategy):
    """
    Flower Strategy for Federated Soft-Voting Ensemble of Gradient Boosted Trees.
    Collects client models, verifies sample counts, and computes global soft-voting weights.
    """

    def __init__(
        self,
        partition_type: str = "iid",
        models_dir: Optional[Path] = None,
        min_fit_clients: int = 3,
        min_available_clients: int = 3,
    ):
        super().__init__()
        self.partition_type = partition_type
        self.models_dir = models_dir or (PROJECT_ROOT / "models" / "federated" / partition_type)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.min_fit_clients = min_fit_clients
        self.min_available_clients = min_available_clients

        self.client_models: Dict[int, lgb.Booster] = {}
        self.client_weights: Dict[int, float] = {}
        self.client_sample_counts: Dict[int, int] = {}
        self.communication_overhead_bytes: int = 0
        self.latest_ensemble_summary: Dict[str, Any] = {}

    def initialize_parameters(self, client_manager: fl.server.client_manager.ClientManager) -> Optional[Parameters]:
        """Initial global parameters. Decision trees train locally from scratch in round 1."""
        return ndarrays_to_parameters([])

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager: fl.server.client_manager.ClientManager
    ) -> List[Tuple[ClientProxy, fl.common.FitIns]]:
        """Configures all available clients for training."""
        config = {
            "server_round": server_round,
            "n_estimators": 150,
            "learning_rate": 0.05,
            "num_leaves": 31,
        }
        fit_ins = fl.common.FitIns(parameters, config)
        clients = client_manager.sample(num_clients=self.min_fit_clients, min_num_clients=self.min_available_clients)
        return [(client, fit_ins) for client in clients]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """
        Collects client model strings and sample counts.
        Constructs sample-weighted soft-voting ensemble.
        """
        if not results:
            return None, {}

        total_samples = sum(fit_res.num_examples for _, fit_res in results)
        total_comm_bytes = 0
        client_info = {}

        for idx, (_, fit_res) in enumerate(results):
            cid = int(fit_res.metrics.get("client_id", idx))
            num_samples = fit_res.num_examples
            weight = float(num_samples / total_samples)

            # Extract model string from byte array
            ndarrays = parameters_to_ndarrays(fit_res.parameters)
            model_bytes = ndarrays[0].tobytes()
            model_str = model_bytes.decode("utf-8")
            total_comm_bytes += len(model_bytes)

            # Reconstruct LightGBM Booster
            booster = lgb.Booster(model_str=model_str)
            self.client_models[cid] = booster
            self.client_weights[cid] = weight
            self.client_sample_counts[cid] = num_samples

            # Save client booster to disk
            client_save_path = self.models_dir / f"client_{cid}_booster.txt"
            booster.save_model(str(client_save_path))

            client_info[cid] = {
                "client_id": cid,
                "train_samples": num_samples,
                "weight": weight,
                "model_size_kb": round(len(model_bytes) / 1024, 2),
                "training_time_sec": float(fit_res.metrics.get("training_time_sec", 0.0))
            }

        self.communication_overhead_bytes = total_comm_bytes

        self.latest_ensemble_summary = {
            "server_round": server_round,
            "partition_type": self.partition_type,
            "total_clients": len(results),
            "total_training_samples": total_samples,
            "total_communication_kb": round(total_comm_bytes / 1024, 2),
            "clients": client_info
        }

        # Return dummy parameters for protocol completion
        return ndarrays_to_parameters([]), {
            "total_samples": total_samples,
            "total_comm_kb": round(total_comm_bytes / 1024, 2)
        }

    def configure_evaluate(
        self, server_round: int, parameters: Parameters, client_manager: fl.server.client_manager.ClientManager
    ) -> List[Tuple[ClientProxy, fl.common.EvaluateIns]]:
        """Evaluation is performed centrally on the held-out test set."""
        return []

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        return None, {}

    def evaluate(self, server_round: int, parameters: Parameters) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        """Server-side evaluation callback (handled in ensemble.py)."""
        return None
