from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_current_user
from .endpoints import (
    alerts,
    auth,
    degradation,
    drift,
    health,
    models,
    monitoring,
    predictions,
)

router = APIRouter()
router.include_router(health.router, prefix="/health", tags=["Health"])
router.include_router(auth.router, prefix="/auth", tags=["Authentication"])
router.include_router(
    predictions.router,
    prefix="/predictions",
    tags=["Predictions"],
    dependencies=[Depends(get_current_user)],
)
router.include_router(
    models.router,
    prefix="/models",
    tags=["Models"],
    dependencies=[Depends(get_current_user)],
)
router.include_router(
    monitoring.router,
    prefix="/monitoring",
    tags=["Monitoring"],
    dependencies=[Depends(get_current_user)],
)
router.include_router(
    drift.router,
    prefix="/drift",
    tags=["Drift"],
    dependencies=[Depends(get_current_user)],
)
router.include_router(
    alerts.router,
    prefix="/alerts",
    tags=["Alerts"],
    dependencies=[Depends(get_current_user)],
)
router.include_router(
    degradation.router,
    prefix="/degradation",
    tags=["Degradation"],
    dependencies=[Depends(get_current_user)],
)