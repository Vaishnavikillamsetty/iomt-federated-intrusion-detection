"""
PURPOSE: The front door of our federated LightGBM method. Start reading here.

The code is split into small files. Each file has one job:

    bins.py             groups feature values into bins
    gateway_trainer.py  work inside one gateway: gradients, clipping, totals per bin
    privacy_noise.py    Differential Privacy: clipping and noise
    server_trees.py     work of the server: chooses the splits and grows the trees
    tree_model.py       the trees, and saving them as a LightGBM file
    settings.py         all training settings
    flower_app.py       connects gateways and server with Flower and SecAgg+

HOW one round works:
    1. The server sends the current model to all gateways.
    2. Each gateway finds the model's mistakes on its own records.
    3. Each gateway clips every record, adds up totals per bin and adds noise.
    4. SecAgg+ hides each table, so the server gets only the sum.
    5. The server uses the sum to grow one level of the next tree.

WHY this file is short: it only collects the names from the files above, so that other
code can write `from federated_learning.fedlgbm import ClientTrainer`.

VIVA: What is new in your method compared with normal LightGBM?
      Normal LightGBM needs all records in one place. Ours builds the same kind of trees
      from totals that are clipped, noised and hidden, so records never leave the gateway.
"""

from federated_learning.bins import bin_column, bin_features, build_fine_grid, edges_from_counts
from federated_learning.gateway_trainer import ClientTrainer
from federated_learning.privacy_noise import calibrate_noise
from federated_learning.server_trees import TreeGrower
from federated_learning.settings import DEFAULT_DELTA, TrainingConfig, default_config
from federated_learning.tree_model import FedLGBMModel, TreeNode, evaluate_model, route_rows

__all__ = [
    "ClientTrainer",
    "DEFAULT_DELTA",
    "FedLGBMModel",
    "TrainingConfig",
    "TreeGrower",
    "TreeNode",
    "bin_column",
    "bin_features",
    "build_fine_grid",
    "calibrate_noise",
    "default_config",
    "edges_from_counts",
    "evaluate_model",
    "route_rows",
]
