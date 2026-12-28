"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: First federated method, soft voting. Divides the WUSTL records between the gateways.
NOW:     In the main method, the split is in splits.py.

Original notes:
IoMT Intrusion Detection System - Federated Client Partitioner
Partitions the WUSTL-EHMS-2020 training dataset across simulated IoMT clients.
Supports both IID (uniform distribution) and Non-IID (heterogeneous distribution) partitioning.
Strictly excludes held-out test data.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class IoMTDataPartitioner:
    def __init__(
        self,
        train_path: Optional[Path] = None,
        feature_names_path: Optional[Path] = None,
        random_state: int = 42
    ):
        self.train_path = train_path or (PROJECT_ROOT / "dataset" / "processed" / "train.csv")
        self.feature_names_path = feature_names_path or (PROJECT_ROOT / "dataset" / "processed" / "feature_names.json")
        self.random_state = random_state

        if not self.train_path.exists():
            raise FileNotFoundError(f"Training dataset not found at: {self.train_path}")

        self.df_train = pd.read_csv(self.train_path)

        with open(self.feature_names_path, "r") as f:
            meta = json.load(f)
            self.feature_columns = meta["features"]

    def partition_iid(self, num_clients: int = 3) -> Dict[int, Dict[str, Any]]:
        """
        IID Partitioning:
        Randomly and uniformly distributes training records across clients while
        preserving class distribution proportionality across all clients.
        """
        rng = np.random.RandomState(self.random_state)
        shuffled_indices = rng.permutation(len(self.df_train))
        split_indices = np.array_split(shuffled_indices, num_clients)

        client_data = {}
        for cid, idxs in enumerate(split_indices):
            client_df = self.df_train.iloc[idxs].copy()
            y = client_df["Label"].astype(int)
            attack_cats = client_df["Attack_Category"].value_counts().to_dict()

            client_data[cid] = {
                "client_id": cid,
                "num_samples": len(client_df),
                "normal_samples": int((y == 0).sum()),
                "attack_samples": int((y == 1).sum()),
                "attack_ratio": float(y.mean()),
                "attack_distribution": {str(k): int(v) for k, v in attack_cats.items()},
                "indices": idxs.tolist(),
            }

        return client_data

    def partition_non_iid(self, num_clients: int = 3) -> Dict[int, Dict[str, Any]]:
        """
        Non-IID Partitioning (Simulated Heterogeneous IoMT Clients):
        Creates deliberate class and attack type heterogeneity:
        - Client 0: Heavy in 'Data Alteration' attacks (sensor telemetry tampering) + normal baseline.
        - Client 1: Heavy in 'Spoofing' attacks (identity/MAC impersonation) + normal baseline.
        - Client 2: Predominantly benign routine traffic with a balanced low-frequency mix of attacks.
        """
        rng = np.random.RandomState(self.random_state)

        normal_df = self.df_train[self.df_train["Label"] == 0]
        data_alt_df = self.df_train[self.df_train["Attack_Category"] == "Data Alteration"]
        spoofing_df = self.df_train[self.df_train["Attack_Category"] == "Spoofing"]

        # Shuffle each category independently
        norm_idx = rng.permutation(normal_df.index.values)
        alt_idx = rng.permutation(data_alt_df.index.values)
        spf_idx = rng.permutation(spoofing_df.index.values)

        # Distribute normal traffic: 35% to Client 0, 35% to Client 1, 30% to Client 2
        norm_splits = np.split(norm_idx, [int(0.35 * len(norm_idx)), int(0.70 * len(norm_idx))])

        # Distribute Data Alteration: 75% to Client 0, 10% to Client 1, 15% to Client 2
        alt_splits = np.split(alt_idx, [int(0.75 * len(alt_idx)), int(0.85 * len(alt_idx))])

        # Distribute Spoofing: 10% to Client 0, 75% to Client 1, 15% to Client 2
        spf_splits = np.split(spf_idx, [int(0.10 * len(spf_idx)), int(0.85 * len(spf_idx))])

        client_indices = {
            0: np.concatenate([norm_splits[0], alt_splits[0], spf_splits[0]]),
            1: np.concatenate([norm_splits[1], alt_splits[1], spf_splits[1]]),
            2: np.concatenate([norm_splits[2], alt_splits[2], spf_splits[2]])
        }

        client_data = {}
        for cid in range(num_clients):
            idxs = rng.permutation(client_indices[cid])
            client_df = self.df_train.loc[idxs].copy()
            y = client_df["Label"].astype(int)
            attack_cats = client_df["Attack_Category"].value_counts().to_dict()

            client_data[cid] = {
                "client_id": cid,
                "num_samples": len(client_df),
                "normal_samples": int((y == 0).sum()),
                "attack_samples": int((y == 1).sum()),
                "attack_ratio": float(y.mean()),
                "attack_distribution": {str(k): int(v) for k, v in attack_cats.items()},
                "indices": idxs.tolist(),
            }

        return client_data

    def get_client_features_and_labels(
        self,
        client_id: int,
        partition_type: str = "iid"
    ) -> Tuple[pd.DataFrame, pd.Series, list]:
        """Returns X_client, y_client, and feature_columns for a specific client."""
        if partition_type.lower() == "iid":
            meta = self.partition_iid()
        elif partition_type.lower() == "non_iid":
            meta = self.partition_non_iid()
        else:
            raise ValueError(f"Unknown partition_type '{partition_type}'. Choose 'iid' or 'non_iid'.")

        indices = meta[client_id]["indices"]
        client_df = self.df_train.loc[indices]

        X_client = client_df[self.feature_columns].copy()
        y_client = client_df["Label"].astype(int).copy()

        return X_client, y_client, self.feature_columns

    def save_partition_manifests(self, metrics_dir: Optional[Path] = None):
        """Saves partition summaries as documented JSON metrics."""
        metrics_dir = metrics_dir or (PROJECT_ROOT / "results" / "metrics")
        metrics_dir.mkdir(parents=True, exist_ok=True)

        iid_data = self.partition_iid()
        non_iid_data = self.partition_non_iid()

        # Remove raw indices for readable manifest summaries
        def clean_summary(d):
            return {
                cid: {k: v for k, v in cdata.items() if k != "indices"}
                for cid, cdata in d.items()
            }

        iid_path = metrics_dir / "client_partitions_iid.json"
        non_iid_path = metrics_dir / "client_partitions_non_iid.json"

        with open(iid_path, "w") as f:
            json.dump({
                "partition_type": "IID",
                "total_train_samples": len(self.df_train),
                "num_clients": len(iid_data),
                "random_state": self.random_state,
                "clients": clean_summary(iid_data)
            }, f, indent=4)

        with open(non_iid_path, "w") as f:
            json.dump({
                "partition_type": "Non-IID",
                "total_train_samples": len(self.df_train),
                "num_clients": len(non_iid_data),
                "random_state": self.random_state,
                "clients": clean_summary(non_iid_data)
            }, f, indent=4)

        print(f"[Partitioner] Saved IID manifest: {iid_path}")
        print(f"[Partitioner] Saved Non-IID manifest: {non_iid_path}")


if __name__ == "__main__":
    p = IoMTDataPartitioner()
    p.save_partition_manifests()
