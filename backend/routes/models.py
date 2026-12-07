"""Model catalog route (Phase 6, Step 2)."""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from backend.schemas.prediction import MAX_BATCH_SIZE
from backend.schemas.responses import ErrorResponse, ModelMetadata, ModelsListResponse
from backend.services.auth import require_roles
from backend.services.preprocessing_service import VALID_INPUT_MODES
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
    """Lists cached authoritative Phase 3 & Phase 4 models and expected 31 WUSTL features."""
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
                num_features=meta["num_features"],
                artifact_paths=safe_paths,
                decision_threshold=meta.get("decision_threshold"),
                client_weights=weights_str,
            )
        )

    return ModelsListResponse(
        success=True,
        models=models_out,
        supported_input_modes=list(VALID_INPUT_MODES),
        feature_count=len(model_service.feature_columns),
        feature_names=list(model_service.feature_columns),
        max_batch_size=MAX_BATCH_SIZE,
        excluded_experimental_note=(
            "Only authoritative Phase 3 centralized and Phase 4 federated models are exposed. "
            "Phase 5 noisy experimental models are excluded; no Differential Privacy guarantee is claimed."
        ),
    )
