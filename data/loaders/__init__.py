"""Unified multi-dataset loaders registry (`wustl_ehms`, `ecu_ioht`, `ciciomt2024`)."""

from typing import Any, Dict
from data.loaders import ciciomt2024, ecu_ioht, wustl_ehms
from data.loaders.base import (
    UNIFIED_ATTACK_FAMILIES,
    DatasetBundle,
    fit_transform_split,
)

LOADERS: Dict[str, Any] = {
    wustl_ehms.DATASET_ID: wustl_ehms,
    ecu_ioht.DATASET_ID: ecu_ioht,
    ciciomt2024.DATASET_ID: ciciomt2024,
}


def load_dataset(dataset_id: str, **kwargs: Any) -> DatasetBundle:
    """Loads a registered dataset by identifier ('wustl_ehms', 'ecu_ioht', 'ciciomt2024')."""
    if dataset_id not in LOADERS:
        raise ValueError(f"Unknown dataset_id {dataset_id!r}. Available: {sorted(LOADERS.keys())}")
    return LOADERS[dataset_id].load(**kwargs)


__all__ = [
    "DatasetBundle",
    "LOADERS",
    "UNIFIED_ATTACK_FAMILIES",
    "ciciomt2024",
    "ecu_ioht",
    "fit_transform_split",
    "load_dataset",
    "wustl_ehms",
]
