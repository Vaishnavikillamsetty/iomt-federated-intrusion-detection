"""
PURPOSE: GET /models gives the list of all loaded models and the features they need.
WHY:     The website uses the list to fill its model menu and the input form.
"""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from backend.schemas.prediction import MAX_BATCH_SIZE
from backend.schemas.responses import ErrorResponse, ModelMetadata, ModelsListResponse
from backend.services.auth import require_roles
from backend.services.record_preparation import ALL_INPUT_MODES
from backend.services.security_utils import to_relative_artifact_path

router = APIRouter(tags=["Models"])


@router.get(
    "/models",
    response_model=ModelsListResponse,
    dependencies=[Depends(require_roles("admin", "analyst", "viewer"))],
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required"},
        403: {"model": ErrorResponse, "description": "Insufficient role permissions"},
        503: {"model": ErrorResponse, "description": "Model service unavailable"},
    },
    summary="List available authoritative intrusion detection models",
)
async def list_models(request: Request):
    """Returns all loaded models, their features and the allowed input modes."""
    model_service = getattr(request.app.state, "model_service", None)
    if model_service is None:
        detail = getattr(request.app.state, "model_load_error", "Models are not loaded.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )

    project_root = getattr(request.app.state, "project_root", None)
    catalog = model_service.list_models()
    models_out = []
    for meta in catalog.values():
        raw_weights = meta.get("client_weights")
        weights_str = (
            {str(k): float(v) for k, v in raw_weights.items()}
            if raw_weights is not None
            else None
        )
        safe_paths = [
            to_relative_artifact_path(p, project_root)
            for p in meta["artifact_paths"]
        ]
        models_out.append(
            ModelMetadata(
                model_id=meta["model_id"],
                model_type=meta["model_type"],
                dataset_id=meta.get("dataset_id", "wustl_ehms"),
                task_type=meta.get("task_type", "binary"),
                num_features=meta["num_features"],
                feature_names=meta.get("feature_names"),
                class_names=meta.get("class_names"),
                artifact_paths=safe_paths,
                decision_threshold=meta.get("decision_threshold"),
                client_weights=weights_str,
            )
        )

    dataset_schemas = (
        model_service.list_dataset_schemas()
        if hasattr(model_service, "list_dataset_schemas")
        else {}
    )

    return ModelsListResponse(
        success=True,
        models=models_out,
        supported_input_modes=list(ALL_INPUT_MODES),
        feature_count=len(model_service.feature_columns),
        feature_names=list(model_service.feature_columns),
        dataset_schemas=dataset_schemas,
        max_batch_size=MAX_BATCH_SIZE,
        excluded_experimental_note=(
            "Legacy WUSTL models plus dataset-prefixed WUSTL-EHMS-2020, ECU-IoHT, and CICIoMT2024 "
            "models are exposed. Phase 5 noisy experimental models remain excluded."
        ),
    )
