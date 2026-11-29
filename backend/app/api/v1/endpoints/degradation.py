from fastapi import APIRouter

from backend.app.api.dependencies import alert_service
from backend.app.schemas.degradation import DegradationSummaryResponse

router = APIRouter()


@router.get("/summary", response_model=DegradationSummaryResponse)
def degradation_summary() -> dict:
    return alert_service.alert_report()