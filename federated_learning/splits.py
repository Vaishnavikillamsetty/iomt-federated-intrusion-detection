"""
PURPOSE: Splits the records in two ways:
         1. into training and test records
         2. the training records into one part per gateway (IID or Non-IID)
WHY:     A model must be tested on records it has never seen. And federated learning needs
         each gateway to have its own records.
OUTPUT:  All functions return ROW NUMBERS, not copies of the records.

VIVA: What is the difference between IID and Non-IID?
      IID: every gateway has the same mix of normal and attack records.
      Non-IID: every gateway has a different mix, like real hospitals.
VIVA: Why do you always use random_state=42?
      It gives the same "random" split every time, so our results can be repeated.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

# A flood attack sends millions of almost equal records. We keep at most this many per file.
MAX_FLOOD_ROWS_PER_FILE = 15000


# ----- 1. Training and test records -----


def split_wustl(bundle, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    PURPOSE: WUSTL split: 80% training and 20% test, same share of every attack type in both.
    OUTPUT:  row numbers for training, validation (a part of the 80%) and test
    """
    rows = np.arange(bundle.num_samples, dtype=np.int64)
    train_and_val, test = train_test_split(
        rows, test_size=0.20, stratify=bundle.multiclass_labels, random_state=random_state
    )
    train, val = train_test_split(
        train_and_val, test_size=0.20, stratify=bundle.binary_labels[train_and_val], random_state=random_state
    )
    return train, val, test


def split_ecu(bundle, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    PURPOSE: ECU-IoHT split. Records of the same 30 seconds always stay together.
    WHY:     Packets that are close in time look almost equal. If one is in training and
             its twin is in the test, the score would look better than it really is.
    OUTPUT:  row numbers for training, validation and test
    """
    rows = np.arange(bundle.num_samples, dtype=np.int64)
    labels, groups = bundle.multiclass_labels, bundle.groups

    test_splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    train_and_val, test = next(test_splitter.split(rows, labels, groups=groups))

    val_splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    train_positions, val_positions = next(
        val_splitter.split(train_and_val, labels[train_and_val], groups=groups[train_and_val])
    )
    return train_and_val[train_positions], train_and_val[val_positions], test


def split_ciciomt(bundle, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    PURPOSE: CICIoMT2024 split. The dataset authors already made train files and test files.
    WHY:     The flood files are huge, so we keep at most 15,000 rows of each in training.
             All other training files, and all test files, are kept complete.
    OUTPUT:  row numbers for training and test
    """
    all_train = np.flatnonzero(bundle.predefined_split == "train")
    test = np.flatnonzero(bundle.predefined_split == "test")
    random = np.random.RandomState(random_state)
    file_of_row = np.asarray(bundle.groups)[all_train]
    family_of_row = np.asarray(bundle.attack_family_labels)[all_train]

    kept_rows: List[np.ndarray] = []
    for file_name in np.unique(file_of_row):
        positions = np.flatnonzero(file_of_row == file_name)
        is_flood = str(family_of_row[positions[0]]) == "DDoS_DoS"
        if is_flood and len(positions) > MAX_FLOOD_ROWS_PER_FILE:
            positions = np.sort(random.choice(positions, size=MAX_FLOOD_ROWS_PER_FILE, replace=False))
        kept_rows.append(all_train[positions])
    return np.sort(np.concatenate(kept_rows)), test


def split_train_test(bundle, dataset_id: str, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    PURPOSE: Gives the training rows and test rows of any of the three datasets.
    WHY:     The federated method has fixed settings and needs no validation rows, so they
             are added back to the training rows.
    """
    if dataset_id == "ciciomt2024":
        return split_ciciomt(bundle, random_state)
    if dataset_id == "wustl_ehms":
        train, val, test = split_wustl(bundle, random_state)
    elif dataset_id == "ecu_ioht":
        train, val, test = split_ecu(bundle, random_state)
    else:
        raise ValueError(f"Unsupported dataset_id: {dataset_id}")
    return np.concatenate([train, val]), test


# ----- 2. One part of the training records per gateway -----


def partition_iid_stratified(y: np.ndarray, num_clients: int = 3, random_state: int = 42) -> List[np.ndarray]:
    """
    PURPOSE: IID split. Every gateway gets the same share of every class.
    HOW:     For each class: mix its rows and cut them into equal parts, one per gateway.
    """
    random = np.random.RandomState(random_state)
    rows_of_gateway: List[List[int]] = [[] for _ in range(num_clients)]
    for label in np.unique(y):
        rows = np.where(y == label)[0]
        random.shuffle(rows)
        for gateway, part in enumerate(np.array_split(rows, num_clients)):
            rows_of_gateway[gateway].extend(part.tolist())
    return _shuffle_each_part(rows_of_gateway, random)


def partition_dirichlet_non_iid(
    y_multi: np.ndarray,
    y_bin: np.ndarray,
    num_clients: int = 3,
    alpha: float = 0.5,
    random_state: int = 42,
    min_samples_per_client: int = 50,
) -> List[np.ndarray]:
    """
    PURPOSE: Non-IID split. Every gateway gets a different mix of classes.
    INPUT:   alpha - how different the gateways are. A smaller alpha makes them more different.
    HOW:     For each class, the Dirichlet distribution draws random shares, for example
             70%, 25% and 5%. The rows of the class are divided in these shares.
             If a gateway gets too few rows, or only one kind (all Normal), we draw again.
    """
    for attempt in range(25):
        random = np.random.RandomState(random_state + attempt * 17)
        rows_of_gateway: List[List[int]] = [[] for _ in range(num_clients)]
        for label in np.unique(y_multi):
            rows = np.where(y_multi == label)[0]
            random.shuffle(rows)
            shares = random.dirichlet(np.full(num_clients, alpha, dtype=np.float64))
            counts = random.multinomial(len(rows), shares)
            start = 0
            for gateway, count in enumerate(counts):
                rows_of_gateway[gateway].extend(rows[start : start + count].tolist())
                start += count

        every_gateway_is_ok = all(
            len(rows) >= min_samples_per_client and len(np.unique(y_bin[rows])) >= 2 for rows in rows_of_gateway
        )
        if every_gateway_is_ok:
            return _shuffle_each_part(rows_of_gateway, random)

    raise RuntimeError(f"Failed to draw balanced Dirichlet(alpha={alpha}) partition across {num_clients} clients.")


def _shuffle_each_part(parts: List[List[int]], random: np.random.RandomState) -> List[np.ndarray]:
    """PURPOSE: Mixes the rows inside each part, so the classes are not in blocks."""
    shuffled = []
    for part in parts:
        rows = np.asarray(part, dtype=np.int64)
        random.shuffle(rows)
        shuffled.append(rows)
    return shuffled
