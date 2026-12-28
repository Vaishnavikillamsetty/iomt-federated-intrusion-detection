"""
PURPOSE: Everything about Differential Privacy (DP): limit each record, then add noise.
WHY:     Even a total can give away something about one patient. With noise, nobody can
         tell for sure if one particular record was used in training.
HOW:     1. clip_records    - one record can change the totals only up to a fixed limit
         2. calibrate_noise - finds how much noise is needed for the chosen epsilon
         3. add_noise       - adds random numbers to the totals before they leave the gateway

VIVA: What is epsilon?
      The privacy level. Smaller epsilon = more noise = more privacy, usually lower accuracy.
VIVA: What is delta?
      A very small chance (here 0.00001) that the epsilon promise does not hold.
VIVA: Why clip before adding noise?
      The noise must hide the largest effect one record can have. Clipping fixes that limit.
"""

from __future__ import annotations

import math
import warnings
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

from federated_learning.settings import TrainingConfig


def clip_records(gradient: np.ndarray, scaled_hessian: np.ndarray, clip_norm: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    PURPOSE: Limits how much one record can change the totals.
    INPUT:   gradient and scaled hessian, one row per record; clip_norm is the limit
    HOW:     Measure the size of each record's numbers. If the size is over the limit,
             make the numbers smaller until the size is equal to the limit.
    """
    record_size = np.sqrt(np.sum(gradient * gradient + scaled_hessian * scaled_hessian, axis=1))
    shrink = np.minimum(1.0, clip_norm / np.maximum(record_size, 1e-12))
    return gradient * shrink[:, None], scaled_hessian * shrink[:, None]


def add_noise(totals: np.ndarray, noise_std: float, random: np.random.Generator) -> np.ndarray:
    """PURPOSE: Adds Gaussian (bell curve) noise to every number. No noise when noise_std is 0."""
    if noise_std > 0.0:
        totals = totals + random.normal(0.0, noise_std, size=totals.shape)
    return totals


def calibrate_noise(cfg: TrainingConfig, num_features: int) -> Dict[str, float]:
    """
    PURPOSE: Finds the noise size, so that the WHOLE training stays inside the chosen epsilon.
    OUTPUT:  noise_multiplier - noise size before it is multiplied by the sensitivity
             achieved_epsilon - the epsilon we really get (never above the target)
             sigma_bins       - noise for round 1 (the bin counts)
             sigma_tree       - noise for every tree level
    HOW:     noise = noise_multiplier x sensitivity.
             Sensitivity is the most that ONE record can change the released numbers:
             - round 1: a record changes one count in each feature and one label count,
               so the sensitivity is sqrt(num_features + 1)
             - tree level: a record changes each chosen feature by at most clip_norm,
               so the sensitivity is clip_norm x sqrt(chosen features)

    VIVA: Who checks the total privacy loss?
          The RDP accountant from the Opacus library. It adds up the loss of all releases.
    """
    features_used = min(cfg.features_per_level, num_features)
    tree_sensitivity = cfg.clip_norm * math.sqrt(features_used)
    bin_sensitivity = math.sqrt(num_features + 1)

    if cfg.dp_enabled:
        noise_multiplier, achieved_epsilon = _find_noise_multiplier(
            float(cfg.target_epsilon), cfg.delta, cfg.sample_rate, cfg.total_steps
        )
    else:
        noise_multiplier, achieved_epsilon = 0.0, float("inf")

    return {
        "noise_multiplier": noise_multiplier,
        "achieved_epsilon": achieved_epsilon,
        "tree_sensitivity": tree_sensitivity,
        "bin_sensitivity": bin_sensitivity,
        "sigma_tree": noise_multiplier * tree_sensitivity,
        "sigma_bins": noise_multiplier * bin_sensitivity,
    }


def _total_epsilon(noise_multiplier: float, sample_rate: float, steps: int, delta: float) -> float:
    """PURPOSE: Asks Opacus for the total epsilon of round 1 plus all tree levels."""
    from opacus.accountants import RDPAccountant

    accountant = RDPAccountant()
    # Each entry is (noise multiplier, share of records used, number of releases).
    accountant.history = [(noise_multiplier, 1.0, 1), (noise_multiplier, sample_rate, steps)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(accountant.get_epsilon(delta=delta))


@lru_cache(maxsize=64)  # remembers old answers, because this search is slow
def _find_noise_multiplier(
    target_epsilon: float, delta: float, sample_rate: float, steps: int
) -> Tuple[float, float]:
    """
    PURPOSE: Finds the smallest noise that still meets the target epsilon.
    HOW:     First double the noise until it is enough. Then search the middle again and
             again (binary search), like guessing a number with "higher" or "lower" hints.
    """
    too_little, enough = 0.05, 1.0
    while _total_epsilon(enough, sample_rate, steps, delta) > target_epsilon:
        enough *= 2.0
        if enough > 1e5:
            raise ValueError("Cannot reach target epsilon")

    for _ in range(60):
        middle = 0.5 * (too_little + enough)
        if _total_epsilon(middle, sample_rate, steps, delta) > target_epsilon:
            too_little = middle
        else:
            enough = middle
    return enough, _total_epsilon(enough, sample_rate, steps, delta)
