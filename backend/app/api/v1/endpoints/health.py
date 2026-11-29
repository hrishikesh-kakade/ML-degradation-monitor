from fastapi import APIRouter

from backend.app.api.dependencies import artifacts
from backend.app.db import session as db_session

router = APIRouter()


@router.get("", summary="API health")
def health() -> dict:
    return {
        "status": "ok",
        "model_artifacts": "ready" if artifacts.ready else "unavailable",
        "database": "ready" if db_session.SessionLocal is not None else "unavailable",
    }
