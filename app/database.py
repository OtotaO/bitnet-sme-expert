"""SQLAlchemy 2.0-style database setup (synchronous engine)."""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from .config import settings

logger = logging.getLogger(__name__)


def sync_url(raw: str) -> URL:
    """Parse ``raw``, mapping any driver onto the sync one this app ships.

    ``postgresql+asyncpg://`` (what earlier templates used) fails at connect time
    on a sync engine, and a bare ``postgresql://`` means psycopg2, which is not a
    dependency. Both become psycopg 3, installed by the ``[postgres]`` extra.
    """
    if raw.startswith("postgres://"):  # Heroku-style alias SQLAlchemy rejects
        raw = "postgresql://" + raw.removeprefix("postgres://")
    url = make_url(raw)
    backend = url.get_backend_name()
    if backend == "postgresql":
        return url.set(drivername="postgresql+psycopg")
    if backend == "sqlite":
        return url.set(drivername="sqlite")
    return url


def engine_options(url: URL) -> dict[str, Any]:
    if url.get_backend_name() != "sqlite":
        return {"pool_pre_ping": True}
    options: dict[str, Any] = {"connect_args": {"check_same_thread": False}}
    if url.database in (None, "", ":memory:"):
        # Otherwise every thread gets its own empty in-memory database.
        options["poolclass"] = StaticPool
    return options


_url = sync_url(settings.DATABASE_URL)
engine = create_engine(_url, **engine_options(_url))
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


class Base(DeclarativeBase):
    """Declarative base for ORM models."""


def init_db() -> None:
    """Bootstrap tables via create_all (no migration tool is wired in yet)."""
    from .models import feedback as _feedback  # noqa: F401 - registers the table

    try:
        Base.metadata.create_all(bind=engine)
    except DBAPIError:
        # Several workers starting together can race between "does the table
        # exist" and "create it". On the second look it does.
        logger.info("database.init.retry")
        Base.metadata.create_all(bind=engine)


@contextmanager
def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_db_session() -> Generator[Session, None, None]:
    """FastAPI dependency wrapper."""
    with get_db() as db:
        yield db
