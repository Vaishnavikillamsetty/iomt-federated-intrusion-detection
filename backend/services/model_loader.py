"""
PURPOSE: Loads all 30 saved models from the models/ folder when the backend starts.
WHY:     Loading takes time, so it is done once. Later every request uses the loaded models.
HOW:     30 models = 3 datasets x 2 questions (attack or not, which attack type) x 5 kinds.
         There is one function for each group of kinds:
         1. load_federated_tree_models - 12 models in models/fedlgbm (OUR MAIN MODELS)
         2. load_soft_voting_models    - 18 models in models/multi (for comparison)

VIVA: Which model is your main model?
      wustl_ehms__fedlgbm_secagg_dp: federated LightGBM with SecAgg+ and privacy noise.
VIVA: Why do you keep the other models?
      For comparison. They show what privacy costs and how a normal model performs.
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import lightgbm as lgb

DATASET_IDS = ("wustl_ehms", "ecu_ioht", "ciciomt2024")
TASKS = ("binary", "multiclass")

MODEL_CENTRALIZED = "centralized_baseline"
MODEL_FEDERATED_IID = "federated_iid"
MODEL_FEDERATED_NON_IID = "federated_non_iid"
MODEL_FEDLGBM_DP = "fedlgbm_secagg_dp"
MODEL_FEDLGBM = "fedlgbm_secagg"
FEDLGBM_MODEL_FILES = {MODEL_FEDLGBM_DP: "eps10_seed42.txt", MODEL_FEDLGBM: "epsinf_seed42.txt"}

ATTACK_THRESHOLD = 0.5  # a probability of 0.5 or more means Attack


@dataclass
class LoadedModel:
    """
    PURPOSE: One model in memory, with everything needed to use it.
    WHY:     All 30 models have the same shape, so one prediction function works for all.
    """

    model_id: str
    dataset_id: str
    task: str  # "binary" or "multiclass"
    class_names: Dict[int, str]
    boosters: Dict[int, lgb.Booster]  # one booster, or one per gateway for soft voting
    weights: Dict[int, float]  # how much each booster counts; together they are 1
    is_soft_voting: bool
    encoder: Dict[str, Any]  # how to prepare the input
    info: Dict[str, Any] = field(default_factory=dict)  # shown by GET /models


def make_model_id(dataset_id: str, task: str, variant: str) -> str:
    """PURPOSE: Builds the model name, for example "ecu_ioht__multiclass__federated_iid"."""
    if task == "binary":
        return f"{dataset_id}__{variant}"
    return f"{dataset_id}__{task}__{variant}"


def load_booster(path: Union[str, Path]) -> lgb.Booster:
    """
    PURPOSE: Loads one LightGBM text file.
    WHY:     Git on Windows can change the line endings of the file. LightGBM then reports
             "Model format error", so we change the line endings back before loading.
    """
    content = Path(path).read_bytes()
    if b"\r\n" not in content:
        return lgb.Booster(model_file=str(path))
    return lgb.Booster(model_str=content.replace(b"\r\n", b"\n").decode("utf-8"))


# ----- Comparison models: normal and soft voting models for all three datasets -----


def _load_gateway_boosters(folder: Path) -> Tuple[Dict[int, lgb.Booster], Dict[int, float], List[str]]:
    """
    PURPOSE: Loads the models of all gateways of one soft voting model, and their weights.
    OUTPUT:  boosters by gateway number, weights by gateway number, the paths of the files
    HOW:     ensemble_meta.json holds the weight of each gateway. A gateway with more records
             has a larger weight. All weights together must be 1.
    """
    meta_path = folder / "ensemble_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Ensemble metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    weights = {int(gateway): float(weight) for gateway, weight in sorted(meta["client_weights"].items())}

    total = sum(weights.values())
    if any(not math.isfinite(weight) or weight < 0.0 for weight in weights.values()) or abs(total - 1.0) > 1e-6:
        raise ValueError(f"Invalid ensemble weights in {meta_path}: {weights}")
    weights = {gateway: weight / total for gateway, weight in weights.items()}

    boosters: Dict[int, lgb.Booster] = {}
    paths: List[str] = []
    for gateway in weights:
        path = folder / f"client_{gateway}_booster.txt"
        if not path.exists():
            raise FileNotFoundError(f"Federated booster not found: {path}")
        boosters[gateway] = load_booster(path)
        paths.append(str(path))
    return boosters, weights, paths + [str(meta_path)]


def load_soft_voting_models(project_root: Path) -> Tuple[List[LoadedModel], Dict[str, Dict[str, Any]]]:
    """
    PURPOSE: Loads the comparison models (soft voting, all data in one place) of all datasets from models/multi.
    OUTPUT:  the models, and the encoder of each dataset
    """
    models: List[LoadedModel] = []
    encoders: Dict[str, Dict[str, Any]] = {}
    for dataset_id in DATASET_IDS:
        folder = project_root / "models" / "multi" / dataset_id
        encoder_path = folder / "preprocessor.joblib"
        if not encoder_path.exists():
            continue
        encoder = joblib.load(encoder_path)
        encoders[dataset_id] = encoder
        name = str(encoder.get("display_name", dataset_id))

        for task in TASKS:
            path = folder / task / MODEL_CENTRALIZED / "model.txt"
            if path.exists():
                models.append(
                    _make_model(
                        dataset_id, task, MODEL_CENTRALIZED, encoder,
                        boosters={0: load_booster(path)},
                        paths=[str(path), str(encoder_path)],
                        description=f"Centralized LightGBM ({name}, {task})",
                    )
                )
            for variant, split in ((MODEL_FEDERATED_IID, "IID"), (MODEL_FEDERATED_NON_IID, "Non-IID Dirichlet a=0.5")):
                if not (folder / task / variant / "ensemble_meta.json").exists():
                    continue
                boosters, weights, paths = _load_gateway_boosters(folder / task / variant)
                models.append(
                    _make_model(
                        dataset_id, task, variant, encoder,
                        boosters=boosters,
                        weights=weights,
                        paths=paths + [str(encoder_path)],
                        description=f"Flower Soft-Voting LightGBM ({name}, {split}, {task})",
                    )
                )
    return models, encoders


# ----- Our main models -----


def load_federated_tree_models(project_root: Path) -> List[LoadedModel]:
    """PURPOSE: Loads the federated LightGBM models trained by federated_learning/flower_app.py."""
    models: List[LoadedModel] = []
    for dataset_id in DATASET_IDS:
        folder = project_root / "models" / "fedlgbm" / dataset_id
        encoder_path = folder / "preprocessor.joblib"
        if not encoder_path.exists():
            continue
        encoder = joblib.load(encoder_path)
        name = str(encoder.get("display_name", dataset_id))

        for task in TASKS:
            for variant, file_name in FEDLGBM_MODEL_FILES.items():
                path = folder / task / "iid" / file_name
                if not path.exists():
                    continue
                privacy = "SecAgg+ and (10, 1e-5)-DP" if variant == MODEL_FEDLGBM_DP else "SecAgg+, no DP"
                models.append(
                    _make_model(
                        dataset_id, task, variant, encoder,
                        boosters={0: load_booster(path)},
                        paths=[str(path), str(encoder_path)],
                        description=f"Federated LightGBM via Flower ({name}, IID, {task}, {privacy})",
                    )
                )
    return models


def _make_model(
    dataset_id: str,
    task: str,
    variant: str,
    encoder: Dict[str, Any],
    boosters: Dict[int, lgb.Booster],
    paths: List[str],
    description: str,
    weights: Optional[Dict[int, float]] = None,
) -> LoadedModel:
    """
    PURPOSE: Builds the LoadedModel of any group.
    INPUT:   weights - only given for soft voting models
    """
    model_id = make_model_id(dataset_id, task, variant)
    names = encoder["binary_label_names"] if task == "binary" else encoder["multiclass_names"]
    class_names = {int(number): str(name) for number, name in sorted(names.items())}
    features = list(encoder["features"])
    info = {
        "model_id": model_id,
        "model_type": description,
        "dataset_id": dataset_id,
        "task_type": task,
        "artifact_paths": paths,
        "num_features": len(features),
        "feature_names": features,
        "class_names": list(class_names.values()),
        "decision_threshold": ATTACK_THRESHOLD if task == "binary" else None,
    }
    if weights is not None:
        info["client_weights"] = dict(weights)
    return LoadedModel(
        model_id=model_id,
        dataset_id=dataset_id,
        task=task,
        class_names=class_names,
        boosters=boosters,
        weights=weights or {0: 1.0},
        is_soft_voting=weights is not None,
        encoder=encoder,
        info=info,
    )
