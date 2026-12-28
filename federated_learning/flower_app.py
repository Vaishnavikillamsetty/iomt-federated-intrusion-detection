"""
Flower (flwr) application for federated LightGBM intrusion detection on IoMT telemetry.

This runs the algorithm in `federated_learning/fedlgbm.py` through Flower's own
simulation engine (`flwr.simulation.run_simulation`): a real `ServerApp`, one `ClientApp`
per edge gateway (Flower SuperNode), and Flower's built-in SecAgg+ secure aggregation
protocol (`SecAggPlusWorkflow` on the server, `secaggplus_mod` on every client).

What each client shares, per federated round
--------------------------------------------
Round 1      : fine-grid feature counts + label counts (to agree on LightGBM bin boundaries)
Rounds 2..N  : gradient / hessian histograms for one level of the next LightGBM tree(s)

Every array is clipped and DP-noised on the client, then masked by SecAgg+, so the server
only ever sees the sum over all clients. Raw telemetry never leaves the client.

The same code runs on physical gateways with `flwr run` / SuperLink / SuperNode; the
simulation engine is used here so the whole federation runs on one machine.
"""

from __future__ import annotations

import json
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
    build_fine_grid,
    calibrate_noise,
)
from federated_learning.fl_data import make_partitions, prepare_dataset  # noqa: E402

# SecAgg+ quantizes every value into [-CLIP_RANGE, CLIP_RANGE] with QUANT_RANGE levels.
SECAGG_CLIP_RANGE = 8.0
SECAGG_QUANT_RANGE = 2**24


@dataclass
class RunSpec:
    """Which data a federation trains on. Written to JSON so every ClientApp can read it."""

    dataset_id: str
    task: str  # "binary" or "multiclass"
    partition: str = "iid"  # "iid" or "non_iid"
    num_clients: int = 3
    dirichlet_alpha: float = 0.5
    seed: int = 42  # client partition and feature order only; never the DP noise
    # None (default): every gateway draws its DP noise from the operating system's randomness.
    # A fixed value makes the noise repeatable, and therefore removable. Use it only in tests.
    noise_seed: Optional[int] = None

    def key(self) -> str:
        return f"{self.dataset_id}-{self.task}-{self.partition}-{self.num_clients}-{self.dirichlet_alpha}-{self.seed}-{self.noise_seed}"


# ---------------------------------------------------------------------------
# ClientApp
# ---------------------------------------------------------------------------

_TRAINERS: Dict[Tuple[str, int], ClientTrainer] = {}
_FINE_GRID: Optional[np.ndarray] = None


def _fine_grid() -> np.ndarray:
    global _FINE_GRID
    if _FINE_GRID is None:
        _FINE_GRID = build_fine_grid()
    return _FINE_GRID


def load_client_trainer(spec: RunSpec, partition_id: int) -> ClientTrainer:
    """Loads ONLY this client's own partition of the training data (cached per process)."""
    key = (spec.key(), int(partition_id))
    if key not in _TRAINERS:
        data = prepare_dataset(spec.dataset_id, random_state=spec.seed)
        parts = make_partitions(
            data, spec.partition, num_clients=spec.num_clients, alpha=spec.dirichlet_alpha, random_state=spec.seed
        )
        idx = parts[int(partition_id)]
        num_class = 1 if spec.task == "binary" else data.num_classes("multiclass")
        _TRAINERS[key] = ClientTrainer(
            data.X_train[idx],
            data.labels(spec.task, "train")[idx],
            num_class=num_class,
            seed=None if spec.noise_seed is None else spec.noise_seed * 1009 + int(partition_id),
        )
    return _TRAINERS[key]


def _unpack_edges(flat: np.ndarray, lengths: np.ndarray) -> List[np.ndarray]:
    out, pos = [], 0
    for n in lengths.astype(np.int64):
        out.append(flat[pos : pos + n].astype(np.float64))
        pos += n
    return out


class IoMTGatewayClient(NumPyClient):
    """One IoMT edge gateway: keeps its telemetry local and returns only private updates."""

    def __init__(self, trainer: ClientTrainer):
        self.trainer = trainer

    def fit(self, parameters: List[np.ndarray], config: Dict[str, Any]):
        t0 = time.perf_counter()
        scale = float(config["secagg_scale"])
        if config["stage"] == "bins":
            update = self.trainer.fine_grid_counts(_fine_grid(), float(config["sigma_local"]))
        else:
            model_text = parameters[0].tobytes().decode("utf-8")
            growing = [fl_tree_from_dict(d) for d in json.loads(parameters[1].tobytes().decode("utf-8"))]
            edges_version = int(config["edges_version"])
            if getattr(self.trainer, "edges_version", None) != edges_version:
                self.trainer.set_bin_edges(_unpack_edges(parameters[2], parameters[3]), int(config["n_bins"]))
                self.trainer.edges_version = edges_version  # type: ignore[attr-defined]
            self.trainer.set_class_weights(json.loads(str(config["class_weights"])))
            self.trainer.sync_global_model(
                model_text, int(config["num_iterations"]), json.loads(str(config["init_score"]))
            )
            update = self.trainer.level_histogram(
                growing,
                depth=int(config["depth"]),
                feature_subset=np.asarray(json.loads(str(config["feature_subset"])), dtype=np.int64),
                sample_rate=float(config["sample_rate"]),
                clip_norm=float(config["clip_norm"]),
                noise_std=float(config["sigma_local"]),
            )
        payload = (update.ravel() / scale).astype(np.float64)
        # num_examples=1: SecAgg+ then returns the plain mean, which the server turns back into a sum.
        return [payload], 1, {"client_compute_sec": float(time.perf_counter() - t0)}


def fl_tree_from_dict(d: Dict[str, Any]):
    from federated_learning.fedlgbm import TreeNode

    return TreeNode.from_dict(d)


class GatewayClientFactory:
    """Picklable `client_fn`: each SuperNode loads its own partition (`partition-id`)."""

    def __init__(self, spec: RunSpec):
        self.spec_json = json.dumps(spec.__dict__)

    def __call__(self, context: Context) -> fl.client.Client:
        spec = RunSpec(**json.loads(self.spec_json))
        pid = int(context.node_config["partition-id"])
        return IoMTGatewayClient(load_client_trainer(spec, pid)).to_client()


def build_client_app(spec: RunSpec, secure_aggregation: bool = True) -> ClientApp:
    mods = [secaggplus_mod] if secure_aggregation else []
    return ClientApp(client_fn=GatewayClientFactory(spec), mods=mods)


# ---------------------------------------------------------------------------
# Server strategy
# ---------------------------------------------------------------------------

class FedLGBMStrategy(fl.server.strategy.Strategy):
    """
    Flower strategy that grows LightGBM trees from securely aggregated, DP-noised
    histograms. It never receives an individual client's update when SecAgg+ is on.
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
        self.noise = calibrate_noise(cfg, len(feature_names))
        root_n = math.sqrt(num_clients)
        self.sigma_bins_local = self.noise["sigma_bins"] / root_n
        self.sigma_tree_local = self.noise["sigma_tree"] / root_n
        # Public bound on any single aggregated value, so it fits SecAgg+'s quantization range.
        bound = max_client_rows + 8.0 * max(self.sigma_bins_local, self.sigma_tree_local) + 1.0
        self.secagg_scale = float(2 ** math.ceil(math.log2(bound))) / (SECAGG_CLIP_RANGE * 0.9)
        self._level: Optional[Tuple[int, int, np.ndarray]] = None
        self._edges_payload: List[np.ndarray] = []
        self.run_nonce = int(np.random.default_rng().integers(1, 2**31 - 1))
        self.bytes_down = 0
        self.bytes_up = 0
        self.client_compute_sec: List[float] = []
        self.round_times: List[float] = []
        self._t_round = 0.0

    @property
    def num_rounds(self) -> int:
        return self.grower.num_rounds

    # -- Flower Strategy API --------------------------------------------------
    def initialize_parameters(self, client_manager):
        return ndarrays_to_parameters([])

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
        self._t_round = time.perf_counter()
        base = {"secagg_scale": self.secagg_scale}
        if server_round == 1:
            config = dict(base, stage="bins", sigma_local=self.sigma_bins_local)
            arrays: List[np.ndarray] = []
        else:
            it, depth = self.grower.step_of_round(server_round)
            fs = self.grower.begin_level(it, depth)
            self._level = (it, depth, fs)
            model = self.grower.model
            arrays = [
                np.frombuffer(model.to_lightgbm_text().encode("utf-8"), dtype=np.uint8),
                np.frombuffer(json.dumps(self.grower.growing_payload()).encode("utf-8"), dtype=np.uint8),
                *self._edges_payload,
            ]
            config = dict(
                base,
                stage="level",
                depth=int(depth),
                feature_subset=json.dumps([int(x) for x in fs]),
                sample_rate=float(self.cfg.sample_rate),
                clip_norm=float(self.cfg.clip_norm),
                sigma_local=float(self.sigma_tree_local),
                num_iterations=int(model.num_iterations),
                init_score=json.dumps(model.init_score),
                class_weights=json.dumps(self.grower.class_weights),
                n_bins=int(self.grower.n_bins),
                edges_version=self.run_nonce,
            )
        params = ndarrays_to_parameters(arrays)
        self.bytes_down += sum(len(t) for t in params.tensors) * self.num_clients
        client_manager.wait_for(self.num_clients)
        clients = client_manager.sample(num_clients=self.num_clients, min_num_clients=self.num_clients)
        return [(c, FitIns(params, config)) for c in clients]

    def aggregate_fit(self, server_round: int, results: List[Tuple[Any, FitRes]], failures):
        if failures or len(results) < self.num_clients:
            raise RuntimeError(f"Round {server_round}: {len(failures)} client failure(s); training stops.")
        arrays = [parameters_to_ndarrays(r.parameters)[0] for _, r in results]
        if self.secure_aggregation:
            # SecAgg+ hands the strategy the mean over all clients (identical for every entry).
            total = arrays[0] * len(results) * self.secagg_scale
        else:
            total = np.sum(arrays, axis=0) * self.secagg_scale
        self.bytes_up += int(arrays[0].nbytes) * len(results)
        for _, r in results:
            if r.metrics and "client_compute_sec" in r.metrics:
                self.client_compute_sec.append(float(r.metrics["client_compute_sec"]))

        if server_round == 1:
            counts = total.reshape(len(self.grower.model.feature_names) + 1, len(self.fine_grid) + 1)
            self.grower.set_bin_edges_from_counts(counts, self.fine_grid, min_count=3.0 * self.noise["sigma_bins"])
            lens = np.array([len(e) for e in self.grower.bin_edges], dtype=np.int64)
            self._edges_payload = [np.concatenate(self.grower.bin_edges).astype(np.float64), lens]
        else:
            assert self._level is not None
            _, depth, fs = self._level
            shape = (self.grower.num_class, 2**depth, len(fs), self.grower.n_bins, 2)
            self.grower.apply_level(depth, fs, total.reshape(shape))
        self.round_times.append(time.perf_counter() - self._t_round)
        return ndarrays_to_parameters([]), {}

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None


def build_server_app(strategy: FedLGBMStrategy, secure_aggregation: bool = True) -> ServerApp:
    app = ServerApp()

    @app.main()
    def main(grid, context: Context) -> None:
        legacy = LegacyContext(context=context, config=ServerConfig(num_rounds=strategy.num_rounds), strategy=strategy)
        if secure_aggregation:
            n = strategy.num_clients
            workflow = DefaultWorkflow(
                fit_workflow=SecAggPlusWorkflow(
                    num_shares=n,
                    reconstruction_threshold=max(2, n // 2 + 1),
                    max_weight=1.0,
                    clipping_range=SECAGG_CLIP_RANGE,
                    quantization_range=SECAGG_QUANT_RANGE,
                )
            )
        else:
            workflow = DefaultWorkflow()
        workflow(grid, legacy)

    return app


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

@dataclass
class FederatedRunResult:
    model: FedLGBMModel
    meta: Dict[str, Any] = field(default_factory=dict)


def run_federated(
    spec: RunSpec, cfg: TrainingConfig, secure_aggregation: bool = True, verbose: bool = False
) -> FederatedRunResult:
    """Trains one federated LightGBM model with Flower's simulation engine and returns it."""
    import logging

    data = prepare_dataset(spec.dataset_id, random_state=spec.seed)
    parts = make_partitions(data, spec.partition, num_clients=spec.num_clients, alpha=spec.dirichlet_alpha, random_state=spec.seed)
    num_class = 1 if spec.task == "binary" else data.num_classes("multiclass")
    strategy = FedLGBMStrategy(
        data.features,
        num_class,
        cfg,
        num_clients=spec.num_clients,
        max_client_rows=max(len(p) for p in parts),
        secure_aggregation=secure_aggregation,
    )
    # Ray workers must be able to import this project.
    py_path = os.environ.get("PYTHONPATH", "")
    if str(PROJECT_ROOT) not in py_path.split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(PROJECT_ROOT), py_path) if p)
    if not verbose:
        from flwr.common.logger import FLOWER_LOGGER as flwr_logger

        flwr_logger.setLevel(logging.WARNING)
    t0 = time.perf_counter()
    run_simulation(
        server_app=build_server_app(strategy, secure_aggregation),
        client_app=build_client_app(spec, secure_aggregation),
        num_supernodes=spec.num_clients,
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
        verbose_logging=verbose,
    )
    wall = time.perf_counter() - t0
    model = strategy.grower.model
    if model.num_iterations != cfg.num_iterations:
        raise RuntimeError(
            f"Federation stopped early: {model.num_iterations}/{cfg.num_iterations} iterations were trained."
        )
    meta = {
        "framework": f"Flower {fl.__version__} simulation engine (ServerApp + {spec.num_clients} ClientApps)",
        "secure_aggregation": "Flower SecAgg+ (SecAggPlusWorkflow + secaggplus_mod)" if secure_aggregation else "off",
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
            "noise_source": (
                "none (DP off)"
                if not cfg.dp_enabled
                else "operating system randomness, fresh for every client process"
                if spec.noise_seed is None
                else f"fixed test seed {spec.noise_seed} (NOT private)"
            ),
        },
        "federated_rounds": strategy.num_rounds,
        "client_partition_sizes": [int(len(p)) for p in parts],
        "n_bins_used": int(strategy.grower.n_bins),
        "communication_kb": {
            "server_to_clients": round(strategy.bytes_down / 1024.0, 1),
            "clients_to_server_before_secagg": round(strategy.bytes_up / 1024.0, 1),
        },
        "wall_time_sec": round(wall, 2),
        "mean_client_compute_ms_per_round": round(1000.0 * float(np.mean(strategy.client_compute_sec)), 3)
        if strategy.client_compute_sec
        else None,
        "config": cfg.to_dict(),
    }
    return FederatedRunResult(model=model, meta=meta)


if __name__ == "__main__":
    import argparse

    from federated_learning.fedlgbm import evaluate_model

    ap = argparse.ArgumentParser(description="Run one federated LightGBM training with Flower.")
    ap.add_argument("--dataset", default="wustl_ehms")
    ap.add_argument("--task", default="binary", choices=["binary", "multiclass"])
    ap.add_argument("--partition", default="iid", choices=["iid", "non_iid"])
    ap.add_argument("--epsilon", type=float, default=float("inf"))
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--no-secagg", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    cfg = TrainingConfig(num_iterations=args.iterations, target_epsilon=args.epsilon)
    spec = RunSpec(dataset_id=args.dataset, task=args.task, partition=args.partition)
    res = run_federated(spec, cfg, secure_aggregation=not args.no_secagg, verbose=args.verbose)
    data = prepare_dataset(args.dataset)
    metrics = evaluate_model(res.model, data.X_test, data.labels(args.task, "test"), data.task_class_names(args.task))
    print(json.dumps({"meta": res.meta, "metrics": {k: v for k, v in metrics.items() if isinstance(v, float)}}, indent=2))
