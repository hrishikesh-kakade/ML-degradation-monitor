from fastapi import APIRouter

from backend.app.api.dependencies import alert_service
from backend.app.schemas.alerts import AlertResponse

router = APIRouter()


@router.get("", response_model=AlertResponse)
def alerts() -> dict:
    return alert_service.alert_report()