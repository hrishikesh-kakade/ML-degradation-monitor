import logging
from datetime import datetime, timezone

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from backend.app.core.config import settings
from backend.app.core.security import hash_session_token
from backend.app.db.models import AuthSession, User
from backend.app.db.session import get_db
from backend.app.ml.artifacts import MLArtifactService
from backend.app.services.alert_service import AlertService
from backend.app.services.drift_service import DriftService
from backend.app.services.monitoring_service import MonitoringService
from backend.app.services.prediction_service import PredictionService

logger = logging.getLogger(__name__)

artifacts = MLArtifactService()
prediction_service = PredictionService(artifacts)
monitoring_service = MonitoringService(settings.reports_dir)
drift_service = DriftService(settings.reports_dir)
alert_service = AlertService(settings.reports_dir)


def get_current_user(
    request: Request,
    db=Depends(get_db),
) -> User:
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication database is not configured.",
        )

    token = request.cookies.get("ml_monitor_session")
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )

    try:
        session = db.execute(
            select(AuthSession).where(
                AuthSession.token_hash == hash_session_token(token)
            )
        ).scalar_one_or_none()
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )

        expires_at = session.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if expires_at <= datetime.now(timezone.utc):
            db.delete(session)
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Your session has expired. Please sign in again.",
            )

        user = db.get(User, session.user_id)
        if user is None:
            db.delete(session)
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )
        return user
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        logger.exception("Could not validate the authentication session")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is temporarily unavailable.",
        ) from exc