"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: Part of the first privacy idea (noise on finished trees).
NOW:     In the main method, federated_learning/privacy_noise.py is used.

Original notes:
Analytical Gaussian Mechanism noise calibration (Balle & Wang, ICML 2018)
and partition-specific Common Random Numbers (CRN) perturbation generation
using numpy.random.SeedSequence and numpy.random.default_rng.

Note: Epsilon is a nominal noise-calibration parameter conditioned on fixed-topology
assumptions. CRN is an experimental variance-reduction technique across epsilon values
within each (partition_type, seed, client_id) and provides no privacy guarantee.
"""

import math
from typing import List, Tuple
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

PARTITION_CODE = {
    "iid": 0,
    "non_iid": 1,
}


def analytical_gaussian_cdf_residual(
    sigma: float,
    delta2: float,
    epsilon: float,
    delta: float = 1e-5,
) -> float:
    """
    Computes f(sigma) - delta for the Balle & Wang (ICML 2018) Analytical Gaussian Mechanism:
        Phi(Delta_2 / (2*sigma) - eps*sigma / Delta_2)
        - exp(eps) * Phi(-Delta_2 / (2*sigma) - eps*sigma / Delta_2) - delta
    Uses log-CDF arithmetic on the second term to avoid float64 overflow/underflow.
    """
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if delta2 <= 0.0:
        raise ValueError(f"delta2 must be positive, got {delta2}")
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")

    z_pos = (delta2 / (2.0 * sigma)) - (epsilon * sigma / delta2)
    z_neg = -(delta2 / (2.0 * sigma)) - (epsilon * sigma / delta2)

    term1 = float(norm.cdf(z_pos))
    log_term2 = float(epsilon) + float(norm.logcdf(z_neg))
    term2 = math.exp(log_term2) if log_term2 > -745.0 else 0.0
    return (term1 - term2) - float(delta)


def solve_analytical_gaussian_sigma(
    delta2: float,
    epsilon: float,
    delta: float = 1e-5,
    residual_tol: float = 1e-6,
) -> Tuple[float, float]:
    """
    Solves for the exact calibrated noise scale sigma* via scipy.optimize.brentq
    and verifies |f(sigma*) - delta| <= residual_tol.
    """
    low = 1e-9
    high = max(delta2 * 2.0, 1.0)
    f_low = analytical_gaussian_cdf_residual(low, delta2, epsilon, delta)
    while f_low <= 0.0:
        low *= 0.1
        f_low = analytical_gaussian_cdf_residual(low, delta2, epsilon, delta)

    f_high = analytical_gaussian_cdf_residual(high, delta2, epsilon, delta)
    while f_high >= 0.0:
        high *= 2.0
        f_high = analytical_gaussian_cdf_residual(high, delta2, epsilon, delta)

    sigma_star = float(
        brentq(
            lambda s: analytical_gaussian_cdf_residual(s, delta2, epsilon, delta),
            low,
            high,
            xtol=1e-12,
            rtol=1e-12,
            maxiter=500,
        )
    )
    residual = abs(analytical_gaussian_cdf_residual(sigma_star, delta2, epsilon, delta))
    if residual > residual_tol:
        raise RuntimeError(
            f"Analytical Gaussian solver residual {residual:.3e} exceeded tolerance {residual_tol:.3e}"
        )
    return sigma_star, residual


def generate_crn_base_vector(
    l_total: int,
    partition_type: str,
    seed: int,
    client_id: int,
) -> Tuple[np.ndarray, List[int]]:
    """
    Generates an isolated standard-normal CRN base vector Z ~ N(0, I_{L_total})
    using numpy.random.SeedSequence([partition_code, seed, client_id]) and default_rng.
    Never mutates global numpy.random.seed().
    """
    ptype = partition_type.lower()
    if ptype not in PARTITION_CODE:
        raise ValueError(f"Unsupported partition_type '{partition_type}'. Expected one of {list(PARTITION_CODE)}")
    if l_total <= 0:
        raise ValueError(f"l_total must be positive, got {l_total}")

    entropy = [PARTITION_CODE[ptype], int(seed), int(client_id)]
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    base_z = rng.standard_normal(l_total).astype(np.float64)
    return base_z, entropy


def scale_crn_perturbation(base_z: np.ndarray, sigma_star: float) -> np.ndarray:
    """Scales a CRN base vector by sigma_star."""
    return np.asarray(base_z, dtype=np.float64) * float(sigma_star)
