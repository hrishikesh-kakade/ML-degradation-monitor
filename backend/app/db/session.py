import logging
from collections.abc import Generator

from backend.app.core.config import settings

logger = logging.getLogger(__name__)
engine = None
SessionLocal = None


def init_database() -> bool:
    global engine, SessionLocal
    if not settings.database_url:
        logger.info("Database integration disabled (DATABASE_URL is not configured)")
        return False
    try:
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        connect_args = (
            {"check_same_thread": False}
            if settings.database_url.startswith("sqlite")
            else {}
        )
        engine = create_engine(settings.database_url, pool_pre_ping=True, connect_args=connect_args)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        from .models import Base
        Base.metadata.create_all(bind=engine)
        logger.info("Database integration initialized")
        return True
    except Exception as exc:
        engine = None
        SessionLocal = None
        logger.exception("Database initialization failed; continuing without database")
        return False


def get_db() -> Generator:
    if SessionLocal is None:
        yield None
        return
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()