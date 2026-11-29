from fastapi import APIRouter

from backend.app.api.dependencies import drift_service
from backend.app.schemas.monitoring import ReportResponse

router = APIRouter()


@router.get("", response_model=ReportResponse)
def drift_summary() -> dict:
    return drift_service.summary()


@router.get("/numerical", response_model=ReportResponse)
def numerical_drift() -> dict:
    return drift_service.numerical()


@router.get("/categorical", response_model=ReportResponse)
def categorical_drift() -> dict:
    return drift_service.categorical()