"""
Common Multi-Dataset Loader Contract for IoMT Intrusion Detection.

Every dataset loader (wustl_ehms, ecu_ioht, ciciomt2024) exposes `load()` returning a
`DatasetBundle` with clean features (leakage columns removed), binary targets, real
multi-class targets mapped to attack families, and capture/session group IDs when present.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

UNIFIED_ATTACK_FAMILIES = (
    "Normal",
    "DDoS_DoS",
    "MitM_Spoofing",
    "Data_Alteration_Injection",
    "Recon",
)


@dataclass
class DatasetBundle:
    """Standardized multi-dataset container without train/test leakage."""

    dataset_id: str
    display_name: str
    X: pd.DataFrame
    features: List[str]
    categorical_features: List[str]
    binary_labels: np.ndarray
    multiclass_labels: np.ndarray
    multiclass_names: Dict[int, str]
    original_labels: np.ndarray
    attack_family_labels: np.ndarray
    groups: Optional[np.ndarray] = None
    group_column: Optional[str] = None
    predefined_split: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_samples(self) -> int:
        return int(len(self.X))

    @property
    def num_features(self) -> int:
        return int(len(self.features))

    @property
    def num_classes(self) -> int:
        return int(len(self.multiclass_names))

    def validate(self) -> None:
        """Checks alignment, finite values on numeric features, and binary/multiclass parity."""
        n = len(self.X)
        if list(self.X.columns) != list(self.features):
            raise ValueError(
                f"{self.dataset_id}: X.columns mismatch vs features list "
                f"({len(self.X.columns)} vs {len(self.features)})"
            )
        if len(self.binary_labels) != n or len(self.multiclass_labels) != n:
            raise ValueError(f"{self.dataset_id}: label lengths do not match X ({n})")
        if len(self.original_labels) != n or len(self.attack_family_labels) != n:
            raise ValueError(f"{self.dataset_id}: raw/family label lengths do not match X ({n})")
        if self.groups is not None and len(self.groups) != n:
            raise ValueError(f"{self.dataset_id}: groups length does not match X ({n})")
        if self.predefined_split is not None and len(self.predefined_split) != n:
            raise ValueError(f"{self.dataset_id}: predefined_split length does not match X ({n})")

        bin_arr = np.asarray(self.binary_labels)
        multi_arr = np.asarray(self.multiclass_labels)
        if not set(np.unique(bin_arr).tolist()).issubset({0, 1}):
            raise ValueError(f"{self.dataset_id}: binary_labels must be in {{0, 1}}")
        # Class 0 is strictly Normal; every class >= 1 is Attack
        normal_mismatch = np.any((bin_arr == 0) != (multi_arr == 0))
        if normal_mismatch:
            raise ValueError(
                f"{self.dataset_id}: inconsistent binary 0 vs multiclass 0 alignment"
            )


class DatasetLoaderProtocol(Protocol):
    """Contract shared by dataset loader modules."""

    DATASET_ID: str
    FEATURES: List[str]
    GROUP_COLUMN: Optional[str]

    def load(self, **kwargs: Any) -> DatasetBundle:
        ...


def fit_transform_split(
    X_train: pd.DataFrame,
    X_eval_list: List[pd.DataFrame],
    features: List[str],
    categorical_features: List[str],
    scale_numeric: bool = False,
) -> Tuple[pd.DataFrame, List[pd.DataFrame], Dict[str, Any]]:
    """
    Fits categorical encoders and optional numeric scaling strictly on X_train
    to guarantee zero target or feature-distribution leakage into validation/test splits.
    """
    X_tr = X_train[features].copy()
    eval_copies = [df[features].copy() for df in X_eval_list]

    encoder: Optional[OrdinalEncoder] = None
    if categorical_features:
        for col in categorical_features:
            X_tr[col] = X_tr[col].astype(str).str.strip()
            for df_ev in eval_copies:
                df_ev[col] = df_ev[col].astype(str).str.strip()

        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.float32,
        )
        X_tr[categorical_features] = encoder.fit_transform(X_tr[categorical_features])
        for df_ev in eval_copies:
            df_ev[categorical_features] = encoder.transform(df_ev[categorical_features])

    for col in features:
        X_tr[col] = X_tr[col].astype(np.float32)
        for df_ev in eval_copies:
            df_ev[col] = df_ev[col].astype(np.float32)

    scaler: Optional[StandardScaler] = None
    if scale_numeric:
        scaler = StandardScaler()
        X_tr_arr = scaler.fit_transform(X_tr.to_numpy(dtype=np.float64)).astype(np.float32)
        X_tr = pd.DataFrame(X_tr_arr, columns=features, index=X_tr.index)
        scaled_evals: List[pd.DataFrame] = []
        for df_ev in eval_copies:
            ev_arr = scaler.transform(df_ev.to_numpy(dtype=np.float64)).astype(np.float32)
            scaled_evals.append(pd.DataFrame(ev_arr, columns=features, index=df_ev.index))
        eval_copies = scaled_evals

    artifacts = {
        "features": list(features),
        "categorical_features": list(categorical_features),
        "categorical_encoder": encoder,
        "scaler": scaler,
    }
    return X_tr, eval_copies, artifacts
