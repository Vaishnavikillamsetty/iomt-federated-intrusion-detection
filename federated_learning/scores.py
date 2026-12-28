"""
PURPOSE: Calculates the test scores (accuracy, F1 and so on) of any model.
WHY:     All models must be scored by the same code, otherwise the comparison is not fair.

HOW to read the scores (example: 100 attacks in the test data):
    precision - of the alerts we raised, how many were real attacks
    recall    - of the 100 real attacks, how many we found
    F1 score  - one number that is high only when precision AND recall are both high
    ROC-AUC   - how well the model puts attacks above normal records (1.0 is perfect)

VIVA: Why do you report F1 and not only accuracy?
      About 87 of 100 WUSTL records are Normal. A model that always says "Normal" gets
      about 87% accuracy and finds no attack at all. Its F1 score is 0.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_scores(y_true: np.ndarray, attack_probability: np.ndarray, seconds: float) -> Dict[str, Any]:
    """
    PURPOSE: Scores a model that answers Normal (0) or Attack (1).
    INPUT:   y_true - real answers, attack_probability - model output from 0 to 1,
             seconds - time the model needed for all records
    HOW:     A record is called an attack when its probability is 0.5 or more.
    """
    y_pred = (attack_probability >= 0.5).astype(np.int32)
    true_normal, false_alarm, missed_attack, found_attack = (
        int(count) for count in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    )
    all_normal = true_normal + false_alarm
    all_attacks = missed_attack + found_attack
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, attack_probability)),
        "pr_auc": float(average_precision_score(y_true, attack_probability)),
        "fpr": false_alarm / all_normal if all_normal > 0 else 0.0,  # share of false alarms
        "fnr": missed_attack / all_attacks if all_attacks > 0 else 0.0,  # share of missed attacks
        "latency_ms_per_sample": _milliseconds_per_record(seconds, len(y_true)),
        "confusion_matrix": {
            "true_negative": true_normal,
            "false_positive": false_alarm,
            "false_negative": missed_attack,
            "true_positive": found_attack,
        },
    }


def multiclass_scores(
    y_true: np.ndarray, class_probability: np.ndarray, class_names: Dict[int, str], seconds: float
) -> Dict[str, Any]:
    """
    PURPOSE: Scores a model that also names the attack type.
    INPUT:   class_probability - one row per record, one column per class
    HOW:     The class with the highest probability is the answer.
             "macro" scores give every class the same importance, also the rare ones.
    """
    y_pred = np.argmax(class_probability, axis=1).astype(np.int32)
    class_ids = sorted(class_names)
    names = [class_names[class_id] for class_id in class_ids]
    matrix = confusion_matrix(y_true, y_pred, labels=class_ids)

    options = {"labels": class_ids, "average": None, "zero_division": 0}
    precision = precision_score(y_true, y_pred, **options)
    recall = recall_score(y_true, y_pred, **options)
    f1 = f1_score(y_true, y_pred, **options)
    per_class = {}
    for i, class_id in enumerate(class_ids):
        per_class[class_names[class_id]] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1_score": float(f1[i]),
            "support": int(np.sum(y_true == class_id)),  # number of real records of this class
        }

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc_ovr_macro": _multiclass_roc_auc(y_true, class_probability, class_ids),
        "latency_ms_per_sample": _milliseconds_per_record(seconds, len(y_true)),
        "class_names": names,
        "per_class_metrics": per_class,
        "confusion_matrix": {"labels": names, "matrix": matrix.tolist()},
    }


def _multiclass_roc_auc(y_true: np.ndarray, class_probability: np.ndarray, class_ids: list) -> Optional[float]:
    """PURPOSE: Average ROC-AUC of all classes. None if a class has no test record."""
    if len(class_ids) <= 2 or len(np.unique(y_true)) != len(class_ids):
        return None
    try:
        return float(roc_auc_score(y_true, class_probability, multi_class="ovr", average="macro"))
    except ValueError:
        return None


def _milliseconds_per_record(seconds: float, n_records: int) -> float:
    return float(seconds / max(1, n_records) * 1000.0)
