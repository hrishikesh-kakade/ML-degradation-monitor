import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from backend.app.api.dependencies import get_current_user
from backend.app.core.config import settings
from backend.app.core.security import (
    create_session_token,
    hash_password,
    hash_session_token,
    password_hash_needs_rehash,
    verify_password,
)
from backend.app.db.models import AuthSession, User
from backend.app.db.session import get_db
from backend.app.schemas.auth import LoginRequest, RegisterRequest, UserResponse

logger = logging.getLogger(__name__)
router = APIRouter()
SESSION_COOKIE = "ml_monitor_session"
SESSION_DURATION = timedelta(hours=12)


def _require_database(db):
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Authentication database is not configured. Set DATABASE_URL "
                "and restart the backend."
            ),
        )
    return db


def _check_request_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin and origin not in settings.cors_origins:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Request origin is not allowed.",
        )


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        max_age=int(SESSION_DURATION.total_seconds()),
        httponly=True,
        secure=settings.environment.lower() not in {"development", "test"},
        samesite="lax",
        path="/api/v1",
    )


def _create_session(db, user: User, response: Response) -> None:
    token = create_session_token()
    session = AuthSession(
        user_id=user.id,
        token_hash=hash_session_token(token),
        expires_at=datetime.now(timezone.utc) + SESSION_DURATION,
    )
    db.add(session)
    db.commit()
    _set_session_cookie(response, token)


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
def register(
    payload: RegisterRequest,
    request: Request,
    db=Depends(get_db),
) -> User:
    _check_request_origin(request)
    db = _require_database(db)
    try:
        duplicate = db.execute(
            select(User.id).where(
                or_(
                    User.email == payload.email,
                    User.username == payload.username,
                )
            )
        ).first()
        if duplicate:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Email or username is already registered.",
            )

        user = User(
            full_name=payload.full_name,
            email=payload.email,
            username=payload.username,
            password_hash=hash_password(payload.password),
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    except HTTPException:
        raise
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email or username is already registered.",
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not register user")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Registration service is temporarily unavailable.",
        ) from exc


@router.post("/login", response_model=UserResponse)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db=Depends(get_db),
) -> User:
    _check_request_origin(request)
    db = _require_database(db)
    try:
        user = db.execute(
            select(User).where(
                or_(
                    User.email == payload.identifier,
                    User.username == payload.identifier,
                )
            )
        ).scalar_one_or_none()
        if user is None or not verify_password(payload.password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email/username or password.",
                headers={"WWW-Authenticate": "Cookie"},
            )

        if password_hash_needs_rehash(user.password_hash):
            user.password_hash = hash_password(payload.password)
        _create_session(db, user, response)
        return user
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not authenticate user")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is temporarily unavailable.",
        ) from exc


@router.get("/me", response_model=UserResponse)
def current_user(user: User = Depends(get_current_user)) -> User:
    return user


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    request: Request,
    response: Response,
    db=Depends(get_db),
) -> Response:
    response.status_code = status.HTTP_204_NO_CONTENT
    _check_request_origin(request)
    token = request.cookies.get(SESSION_COOKIE)
    if db is not None and token:
        try:
            session = db.execute(
                select(AuthSession).where(
                    AuthSession.token_hash == hash_session_token(token)
                )
            ).scalar_one_or_none()
            if session is not None:
                db.delete(session)
                db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Could not revoke authentication session")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Logout service is temporarily unavailable.",
            ) from exc
    response.delete_cookie(
        key=SESSION_COOKIE,
        httponly=True,
        secure=settings.environment.lower() not in {"development", "test"},
        samesite="lax",
        path="/api/v1",
    )
    return response
