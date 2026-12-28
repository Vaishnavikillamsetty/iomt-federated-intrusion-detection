"""
PURPOSE: Keeps all training settings of the federated LightGBM model in one place.
WHY:     The experiments, the command line and the speed test must all use the same settings.

VIVA: Why do you use fewer trees with privacy (20) than without privacy (80)?
      Every tree level releases numbers, and every release uses some privacy budget.
      With fewer releases we can add less noise to each one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

DEFAULT_DELTA = 1e-5


@dataclass
class TrainingConfig:
    """PURPOSE: The settings of one training run."""

    # Tree settings
    num_iterations: int = 60  # number of trees (for multiclass: trees per class)
    max_depth: int = 4  # levels per tree
    learning_rate: float = 0.3  # how strongly each new tree corrects the old ones
    n_bins: int = 64  # most bins per feature
    features_per_level: int = 12  # features picked at random for each tree level
    reg_lambda: float = 1.0  # keeps leaf values small (less overfitting)
    min_child_hess: float = 1.0  # a node needs at least this much data (sum of hessians)
    max_abs_leaf: float = 2.0  # largest leaf value allowed

    # Privacy settings
    clip_norm: float = 1.0  # the most that one record can change the totals
    sample_rate: float = 1.0  # share of records used in each round
    target_epsilon: Optional[float] = None  # privacy level; None or inf means no noise
    delta: float = DEFAULT_DELTA  # small chance that the epsilon promise does not hold

    class_weighting: str = "sqrt_balanced_multiclass"  # or "none"
    seed: int = 42

    @property
    def dp_enabled(self) -> bool:
        """True when privacy noise is switched on."""
        return self.target_epsilon is not None and math.isfinite(self.target_epsilon)

    @property
    def total_steps(self) -> int:
        """Number of tree levels that are grown in the whole training."""
        return self.num_iterations * self.max_depth

    def to_dict(self) -> Dict[str, Any]:
        settings = dict(self.__dict__)
        settings["target_epsilon"] = self.target_epsilon if self.dp_enabled else "inf"
        return settings


def default_config(epsilon: float, seed: int = 42) -> TrainingConfig:
    """
    PURPOSE: Returns the final settings used for the saved models.
    INPUT:   epsilon - privacy level (1, 5 or 10), or inf for no privacy noise
    """
    if math.isfinite(epsilon):
        return TrainingConfig(
            num_iterations=20,
            max_depth=5,
            features_per_level=8,
            n_bins=255,
            learning_rate=0.3,
            reg_lambda=20.0,
            min_child_hess=20.0,
            sample_rate=1.0,
            target_epsilon=float(epsilon),
            seed=seed,
        )
    return TrainingConfig(
        num_iterations=80,
        max_depth=6,
        features_per_level=16,
        n_bins=255,
        learning_rate=0.3,
        reg_lambda=1.0,
        min_child_hess=1.0,
        sample_rate=1.0,
        target_epsilon=None,
        seed=seed,
    )
