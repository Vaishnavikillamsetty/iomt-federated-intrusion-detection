"""
Phase 5: Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis.
Note: Epsilon is strictly a nominal noise-calibration parameter under fixed-topology assumptions,
NOT a record-level, model-level, or patient-level Differential Privacy guarantee.
"""

from privacy.clipping import (
    count_tree_leaves,
    extract_leaf_structure,
    clip_leaf_values,
    strip_leaf_values,
    verify_non_leaf_topology_equal,
)
from privacy.differential_privacy import (
    PARTITION_CODE,
    solve_analytical_gaussian_sigma,
    analytical_gaussian_cdf_residual,
    generate_crn_base_vector,
    scale_crn_perturbation,
)
from privacy.conditional_accountant import (
    compute_dynamic_sensitivity,
    build_client_record,
    build_ensemble_record,
    validate_client_record,
    validate_ensemble_record,
)

__all__ = [
    "count_tree_leaves",
    "extract_leaf_structure",
    "clip_leaf_values",
    "strip_leaf_values",
    "verify_non_leaf_topology_equal",
    "PARTITION_CODE",
    "solve_analytical_gaussian_sigma",
    "analytical_gaussian_cdf_residual",
    "generate_crn_base_vector",
    "scale_crn_perturbation",
    "compute_dynamic_sensitivity",
    "build_client_record",
    "build_ensemble_record",
    "validate_client_record",
    "validate_ensemble_record",
]
