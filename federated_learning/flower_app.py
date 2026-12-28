"""
PURPOSE: Connects the gateways and the server with the Flower framework.
WHY:     Flower sends the messages between server and clients. It also gives us SecAgg+,
         which hides the update of every single gateway from the server.
HOW:     IoMTGatewayClient - the client side, one per gateway. It calls gateway_trainer.py.
         FedLGBMStrategy   - the server side. It calls server_trees.py.
         run_federated     - starts everything on one computer (Flower simulation).

    Round 1       : gateways send bin counts        -> server chooses the bin borders
    Rounds 2 to N : gateways send gradient totals   -> server grows one tree level

RUN:
    python federated_learning/flower_app.py --dataset wustl_ehms --epsilon 10

VIVA: What is a Flower strategy?
      The rules of the server: what to send to the clients, and how to combine the answers.
VIVA: What does SecAgg+ do?
      It adds secret masks to every update. The masks cancel out in the sum, so the server
      sees the correct total, but not the numbers of one gateway.
VIVA: Are the three gateways real devices?
      No. Flower runs them as separate clients on one computer. Each client loads only its
      own part of the data. The same Flower design is made to run on real machines too.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")
os.environ.setdefault("RAY_DEDUP_LOGS", "0")

import flwr as fl  # noqa: E402
from flwr.client import NumPyClient  # noqa: E402
from flwr.client.mod import secaggplus_mod  # noqa: E402
from flwr.clientapp import ClientApp  # noqa: E402
from flwr.common import Context, FitIns, FitRes, Parameters, ndarrays_to_parameters, parameters_to_ndarrays  # noqa: E402
from flwr.server import LegacyContext, ServerConfig  # noqa: E402
from flwr.server.workflow import DefaultWorkflow, SecAggPlusWorkflow  # noqa: E402
from flwr.serverapp import ServerApp  # noqa: E402
from flwr.simulation import run_simulation  # noqa: E402

from federated_learning.fedlgbm import (  # noqa: E402
    ClientTrainer,
    FedLGBMModel,
    TrainingConfig,
    TreeGrower,
    TreeNode,
    build_fine_grid,
    calibrate_noise,
    default_config,
    evaluate_model,
)
from federated_learning.fl_data import DATASETS, PreparedDataset, make_partitions, prepare_dataset  # noqa: E402

# SecAgg+ works with whole numbers. It cuts the range from -8 to +8 into 2**24 small steps.
SECAGG_CLIP_RANGE = 8.0
SECAGG_QUANT_RANGE = 2**24


@dataclass
class RunSpec:
    """PURPOSE: Says which data a training run uses. Every client gets a copy of it."""

    dataset_id: str
    task: str  # "binary" (Normal/Attack) or "multiclass" (attack type)
    partition: str = "iid"  # "iid" or "non_iid"
    num_clients: int = 3  # number of gateways
    dirichlet_alpha: float = 0.5  # how different the gateways are in the Non-IID split
    seed: int = 42  # for the data split and the feature choice, never for the noise
    # None: the noise comes from the operating system, so nobody can repeat it.
    # A number makes the noise repeatable, and then it is NOT private. Only for tests.
    noise_seed: Optional[int] = None

    def key(self) -> str:
        """PURPOSE: One text that is different for every different run."""
        return "-".join(str(value) for value in self.__dict__.values())

    def model_classes(self, data: PreparedDataset) -> int:
        """PURPOSE: How many trees per iteration: 1 for Normal/Attack, else one per attack type."""
        return 1 if self.task == "binary" else data.num_classes("multiclass")

    def split_between_gateways(self, data: PreparedDataset) -> List[np.ndarray]:
        """PURPOSE: The row numbers that belong to each gateway."""
        return make_partitions(
            data, self.partition, num_clients=self.num_clients, alpha=self.dirichlet_alpha, random_state=self.seed
        )


# ---------------------------------------------------------------------------
# Small helpers: Flower sends NumPy arrays, so text must be changed to an array
# ---------------------------------------------------------------------------


def text_to_array(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8)


def array_to_text(array: np.ndarray) -> str:
    return array.tobytes().decode("utf-8")


# ---------------------------------------------------------------------------
# Client side: one IoMT gateway
# ---------------------------------------------------------------------------

# Flower makes a new client object in every round. We keep the trainers here, so a gateway
# does not have to load its records again each time.
_TRAINERS: Dict[Tuple[str, int], ClientTrainer] = {}


def load_client_trainer(spec: RunSpec, gateway_id: int) -> ClientTrainer:
    """PURPOSE: Loads ONLY the records of this one gateway."""
    key = (spec.key(), gateway_id)
    if key not in _TRAINERS:
        data = prepare_dataset(spec.dataset_id, random_state=spec.seed)
        rows = spec.split_between_gateways(data)[gateway_id]
        _TRAINERS[key] = ClientTrainer(
            data.X_train[rows],
            data.labels(spec.task, "train")[rows],
            num_class=spec.model_classes(data),
            seed=None if spec.noise_seed is None else spec.noise_seed * 1009 + gateway_id,
        )
    return _TRAINERS[key]


class IoMTGatewayClient(NumPyClient):
    """PURPOSE: One gateway. It keeps its records and returns only totals with noise."""

    def __init__(self, trainer: ClientTrainer):
        self.trainer = trainer

    def fit(self, parameters: List[np.ndarray], config: Dict[str, Any]):
        """
        PURPOSE: Flower calls this function in every round.
        INPUT:   parameters - arrays from the server (model, tree, bin borders)
                 config     - small settings for this round
        OUTPUT:  the update, the number 1, and the time that was used
        """
        start = time.perf_counter()
        if config["stage"] == "bins":
            update = self._count_bins(config)
        else:
            update = self._make_tree_level_update(parameters, config)

        # Make the numbers small enough for SecAgg+. The server multiplies them back.
        update = update.ravel() / float(config["secagg_scale"])
        # We say "1 example", so that SecAgg+ gives a simple average over the gateways.
        return [update], 1, {"client_compute_sec": time.perf_counter() - start}

    def _count_bins(self, config: Dict[str, Any]) -> np.ndarray:
        """PURPOSE: Round 1. Counts the values per fine bin."""
        return self.trainer.fine_grid_counts(build_fine_grid(), float(config["sigma_local"]))

    def _make_tree_level_update(self, parameters: List[np.ndarray], config: Dict[str, Any]) -> np.ndarray:
        """PURPOSE: All later rounds. Makes the gradient totals for one tree level."""
        model_text = array_to_text(parameters[0])
        growing_trees = [TreeNode.from_dict(tree) for tree in json.loads(array_to_text(parameters[1]))]
        self._receive_bin_edges(parameters[2], parameters[3], config)

        self.trainer.set_class_weights(json.loads(config["class_weights"]))
        self.trainer.sync_global_model(model_text, config["num_iterations"], json.loads(config["init_score"]))
        return self.trainer.level_histogram(
            growing_trees,
            depth=config["depth"],
            feature_subset=np.asarray(json.loads(config["feature_subset"]), dtype=np.int64),
            sample_rate=config["sample_rate"],
            clip_norm=config["clip_norm"],
            noise_std=config["sigma_local"],
        )

    def _receive_bin_edges(self, all_edges: np.ndarray, edges_per_feature: np.ndarray, config: Dict[str, Any]) -> None:
        """
        PURPOSE: Reads the bin borders from the server, once per training run.
        INPUT:   all_edges - the borders of all features in one long array
                 edges_per_feature - how many borders belong to each feature
        """
        if getattr(self.trainer, "edges_version", None) == config["edges_version"]:
            return
        cut_positions = np.cumsum(edges_per_feature)[:-1]
        self.trainer.set_bin_edges(np.split(all_edges, cut_positions), config["n_bins"])
        self.trainer.edges_version = config["edges_version"]


class GatewayClientFactory:
    """
    PURPOSE: Makes the client object when Flower asks for gateway 0, 1 or 2.
    WHY:     Flower runs the clients in other processes, so it needs an object it can copy there.
    """

    def __init__(self, spec: RunSpec):
        self.spec = spec

    def __call__(self, context: Context) -> fl.client.Client:
        gateway_id = int(context.node_config["partition-id"])
        return IoMTGatewayClient(load_client_trainer(self.spec, gateway_id)).to_client()


def build_client_app(spec: RunSpec, secure_aggregation: bool = True) -> ClientApp:
    """PURPOSE: The Flower app of the gateways. secaggplus_mod hides each update with masks."""
    mods = [secaggplus_mod] if secure_aggregation else []
    return ClientApp(client_fn=GatewayClientFactory(spec), mods=mods)


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------


class FedLGBMStrategy(fl.server.strategy.Strategy):
    """
    PURPOSE: The rules of the server. In every round Flower calls
             1. configure_fit - what do we send to the gateways?
             2. aggregate_fit - what do we do with the sum of their answers?
    """

    def __init__(
        self,
        feature_names: List[str],
        num_class: int,
        cfg: TrainingConfig,
        num_clients: int,
        max_client_rows: int,
        secure_aggregation: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.num_clients = num_clients
        self.secure_aggregation = secure_aggregation
        self.grower = TreeGrower(feature_names, num_class, cfg)
        self.fine_grid = build_fine_grid()

        # Each gateway adds only a part of the noise. Together the parts give the full noise.
        # Noise adds up by its square, so we divide by the square root of the gateways.
        self.noise = calibrate_noise(cfg, len(feature_names))
        self.sigma_bins_local = self.noise["sigma_bins"] / math.sqrt(num_clients)
        self.sigma_tree_local = self.noise["sigma_tree"] / math.sqrt(num_clients)
        self.secagg_scale = self._find_secagg_scale(max_client_rows)

        self._current_level: Tuple[int, np.ndarray] = (0, np.array([]))  # depth and chosen features
        self._bin_edges_message: List[np.ndarray] = []
        # A new number per run, so the gateways know when the bin borders are new.
        self.edges_version = int(np.random.default_rng().integers(1, 2**31 - 1))

        # Only for the report: sent bytes and time
        self.bytes_down = 0
        self.bytes_up = 0
        self.client_compute_sec: List[float] = []

    def _find_secagg_scale(self, max_client_rows: int) -> float:
        """
        PURPOSE: Finds one number to divide all updates by, so they fit the SecAgg+ range.
        HOW:     The largest total of a gateway is its number of records plus some noise.
        """
        largest_noise = 8.0 * max(self.sigma_bins_local, self.sigma_tree_local)
        largest_total = max_client_rows + largest_noise + 1.0
        next_power_of_two = float(2 ** math.ceil(math.log2(largest_total)))
        return next_power_of_two / (SECAGG_CLIP_RANGE * 0.9)

    @property
    def num_rounds(self) -> int:
        return self.grower.num_rounds

    # ----- 1. What the server sends -----

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
        """PURPOSE: Prepares the message of this round and sends it to all gateways."""
        if server_round == 1:
            arrays, config = self._bin_round_message()
        else:
            arrays, config = self._tree_round_message(server_round)
        config["secagg_scale"] = self.secagg_scale

        message = ndarrays_to_parameters(arrays)
        self.bytes_down += sum(len(tensor) for tensor in message.tensors) * self.num_clients
        client_manager.wait_for(self.num_clients)
        clients = client_manager.sample(num_clients=self.num_clients, min_num_clients=self.num_clients)
        return [(client, FitIns(message, config)) for client in clients]

    def _bin_round_message(self) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """PURPOSE: Round 1. There is no model yet, so only the noise size is sent."""
        return [], {"stage": "bins", "sigma_local": self.sigma_bins_local}

    def _tree_round_message(self, server_round: int) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """PURPOSE: Later rounds. Sends the model, the unfinished tree and the settings."""
        iteration, depth = self.grower.step_of_round(server_round)
        chosen_features = self.grower.begin_level(iteration, depth)
        self._current_level = (depth, chosen_features)

        model = self.grower.model
        arrays = [
            text_to_array(model.to_lightgbm_text()),
            text_to_array(json.dumps(self.grower.growing_payload())),
            *self._bin_edges_message,
        ]
        config = {
            "stage": "level",
            "depth": depth,
            "feature_subset": json.dumps(chosen_features.tolist()),
            "sample_rate": float(self.cfg.sample_rate),
            "clip_norm": float(self.cfg.clip_norm),
            "sigma_local": float(self.sigma_tree_local),
            "num_iterations": model.num_iterations,
            "init_score": json.dumps(model.init_score),
            "class_weights": json.dumps(self.grower.class_weights),
            "n_bins": self.grower.n_bins,
            "edges_version": self.edges_version,
        }
        return arrays, config

    # ----- 2. What the server does with the answers -----

    def aggregate_fit(self, server_round: int, results: List[Tuple[Any, FitRes]], failures):
        """PURPOSE: Takes the sum of all updates and uses it for the bins or for the tree."""
        if failures or len(results) < self.num_clients:
            raise RuntimeError(f"Round {server_round}: {len(failures)} client failure(s); training stops.")

        total = self._sum_of_updates(results)
        if server_round == 1:
            self._finish_bin_round(total)
        else:
            self._finish_tree_round(total)
        return ndarrays_to_parameters([]), {}

    def _sum_of_updates(self, results: List[Tuple[Any, FitRes]]) -> np.ndarray:
        """
        PURPOSE: Gets the sum over all gateways.
        WHY:     With SecAgg+ the server receives only the average, the same one for every
                 gateway. Average x number of gateways = sum.
        """
        updates = [parameters_to_ndarrays(result.parameters)[0] for _, result in results]
        self.bytes_up += int(updates[0].nbytes) * len(results)
        for _, result in results:
            if result.metrics and "client_compute_sec" in result.metrics:
                self.client_compute_sec.append(float(result.metrics["client_compute_sec"]))

        if self.secure_aggregation:
            return updates[0] * len(results) * self.secagg_scale
        return np.sum(updates, axis=0) * self.secagg_scale

    def _finish_bin_round(self, total: np.ndarray) -> None:
        """PURPOSE: Round 1. Chooses the bin borders and keeps them ready for the gateways."""
        counts = total.reshape(self.grower.num_features + 1, len(self.fine_grid) + 1)
        # Counts below 3 x noise are probably only noise, so they are ignored.
        self.grower.set_bin_edges_from_counts(counts, self.fine_grid, min_count=3.0 * self.noise["sigma_bins"])
        edges = self.grower.bin_edges
        edges_per_feature = np.array([len(feature_edges) for feature_edges in edges], dtype=np.int64)
        self._bin_edges_message = [np.concatenate(edges).astype(np.float64), edges_per_feature]

    def _finish_tree_round(self, total: np.ndarray) -> None:
        """PURPOSE: Later rounds. Grows one level of the tree."""
        depth, chosen_features = self._current_level
        table_shape = (self.grower.num_class, 2**depth, len(chosen_features), self.grower.n_bins, 2)
        self.grower.apply_level(depth, chosen_features, total.reshape(table_shape))

    # ----- Flower asks for these functions too, but we do not need them -----

    def initialize_parameters(self, client_manager):
        return ndarrays_to_parameters([])

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None


def build_server_app(strategy: FedLGBMStrategy, secure_aggregation: bool = True) -> ServerApp:
    """
    PURPOSE: The Flower app of the server.
    HOW:     DefaultWorkflow runs the rounds. SecAggPlusWorkflow adds the secure sum.
             reconstruction_threshold: how many gateways are needed to remove the masks.
    """
    app = ServerApp()

    @app.main()
    def main(grid, context: Context) -> None:
        if secure_aggregation:
            gateways = strategy.num_clients
            workflow = DefaultWorkflow(
                fit_workflow=SecAggPlusWorkflow(
                    num_shares=gateways,
                    reconstruction_threshold=max(2, gateways // 2 + 1),
                    max_weight=1.0,
                    clipping_range=SECAGG_CLIP_RANGE,
                    quantization_range=SECAGG_QUANT_RANGE,
                )
            )
        else:
            workflow = DefaultWorkflow()
        server_config = ServerConfig(num_rounds=strategy.num_rounds)
        workflow(grid, LegacyContext(context=context, config=server_config, strategy=strategy))

    return app


# ---------------------------------------------------------------------------
# Start a complete training
# ---------------------------------------------------------------------------


@dataclass
class FederatedRunResult:
    """PURPOSE: The trained model, and details about the training (privacy, rounds, time)."""

    model: FedLGBMModel
    meta: Dict[str, Any] = field(default_factory=dict)


def run_federated(
    spec: RunSpec, cfg: TrainingConfig, secure_aggregation: bool = True, verbose: bool = False
) -> FederatedRunResult:
    """
    PURPOSE: Trains one federated model from start to end.
    INPUT:   spec - which data, cfg - training and privacy settings
    OUTPUT:  the trained model and the details of the run
    HOW:     1. divide the records between the gateways
             2. create the server rules (strategy)
             3. let Flower run all rounds
             4. check that all trees were trained
    """
    data = prepare_dataset(spec.dataset_id, random_state=spec.seed)
    gateway_rows = spec.split_between_gateways(data)
    strategy = FedLGBMStrategy(
        data.features,
        spec.model_classes(data),
        cfg,
        num_clients=spec.num_clients,
        max_client_rows=max(len(rows) for rows in gateway_rows),
        secure_aggregation=secure_aggregation,
    )
    _prepare_flower(verbose)

    start = time.perf_counter()
    run_simulation(
        server_app=build_server_app(strategy, secure_aggregation),
        client_app=build_client_app(spec, secure_aggregation),
        num_supernodes=spec.num_clients,
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
        verbose_logging=verbose,
    )
    seconds = time.perf_counter() - start

    model = strategy.grower.model
    if model.num_iterations != cfg.num_iterations:
        raise RuntimeError(
            f"Federation stopped early: {model.num_iterations}/{cfg.num_iterations} iterations were trained."
        )
    return FederatedRunResult(model=model, meta=describe_run(spec, cfg, strategy, gateway_rows, seconds))


def _prepare_flower(verbose: bool) -> None:
    """PURPOSE: Lets the client processes find this project, and hides long log messages."""
    python_path = os.environ.get("PYTHONPATH", "")
    if str(PROJECT_ROOT) not in python_path.split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join(path for path in (str(PROJECT_ROOT), python_path) if path)
    if not verbose:
        from flwr.common.logger import FLOWER_LOGGER

        FLOWER_LOGGER.setLevel(logging.WARNING)


def describe_run(
    spec: RunSpec, cfg: TrainingConfig, strategy: FedLGBMStrategy, gateway_rows: List[np.ndarray], seconds: float
) -> Dict[str, Any]:
    """PURPOSE: Collects the details of a run for the result file: privacy, rounds, bytes, time."""
    if strategy.secure_aggregation:
        secagg_text = "Flower SecAgg+ (SecAggPlusWorkflow + secaggplus_mod)"
    else:
        secagg_text = "off"

    if not cfg.dp_enabled:
        noise_source = "none (DP off)"
    elif spec.noise_seed is None:
        noise_source = "operating system randomness, fresh for every client process"
    else:
        noise_source = f"fixed test seed {spec.noise_seed} (NOT private)"

    gateway_ms = None
    if strategy.client_compute_sec:
        gateway_ms = round(1000.0 * float(np.mean(strategy.client_compute_sec)), 3)

    return {
        "framework": f"Flower {fl.__version__} simulation engine (ServerApp + {spec.num_clients} ClientApps)",
        "secure_aggregation": secagg_text,
        "differential_privacy": {
            "enabled": cfg.dp_enabled,
            "target_epsilon": cfg.target_epsilon if cfg.dp_enabled else "inf",
            "achieved_epsilon": strategy.noise["achieved_epsilon"] if cfg.dp_enabled else "inf",
            "delta": cfg.delta,
            "accountant": "opacus.accountants.RDPAccountant",
            "noise_multiplier": strategy.noise["noise_multiplier"],
            "sigma_tree_total": strategy.noise["sigma_tree"],
            "sigma_bins_total": strategy.noise["sigma_bins"],
            "clip_norm": cfg.clip_norm,
            "sample_rate": cfg.sample_rate,
            "releases": 1 + cfg.total_steps,
            "noise_source": noise_source,
        },
        "federated_rounds": strategy.num_rounds,
        "client_partition_sizes": [int(len(rows)) for rows in gateway_rows],
        "n_bins_used": int(strategy.grower.n_bins),
        "communication_kb": {
            "server_to_clients": round(strategy.bytes_down / 1024.0, 1),
            "clients_to_server_before_secagg": round(strategy.bytes_up / 1024.0, 1),
        },
        "wall_time_sec": round(seconds, 2),
        "mean_client_compute_ms_per_round": gateway_ms,
        "config": cfg.to_dict(),
    }


def main() -> None:
    """
    PURPOSE: Trains one model from the command line and prints its test scores.
    WHY:     It uses default_config, the same settings as the saved models.
             It does not save the model. run_experiments.py does that.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Run one federated LightGBM training with Flower.")
    parser.add_argument("--dataset", default="wustl_ehms", choices=list(DATASETS))
    parser.add_argument("--task", default="binary", choices=["binary", "multiclass"])
    parser.add_argument("--partition", default="iid", choices=["iid", "non_iid"])
    parser.add_argument("--epsilon", type=float, default=10.0, help="privacy level; inf = no noise")
    parser.add_argument("--iterations", type=int, default=None, help="number of trees (default: final setting)")
    parser.add_argument("--no-secagg", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    cfg = default_config(args.epsilon)
    if args.iterations is not None:
        cfg.num_iterations = args.iterations
    spec = RunSpec(dataset_id=args.dataset, task=args.task, partition=args.partition)
    result = run_federated(spec, cfg, secure_aggregation=not args.no_secagg, verbose=args.verbose)

    data = prepare_dataset(args.dataset)
    scores = evaluate_model(result.model, data.X_test, data.labels(args.task, "test"), data.task_class_names(args.task))
    main_scores = {name: value for name, value in scores.items() if isinstance(value, float)}
    print(json.dumps({"meta": result.meta, "metrics": main_scores}, indent=2))


if __name__ == "__main__":
    main()
