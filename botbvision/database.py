"""Database layer: SQLAlchemy models plus a lightweight, explicit migration
runner suitable for SQLite deployments on small hosts.

Schema versions:
    1 - initial schema (users, competitions, images, analyses, candidates,
        system_logs, integration_status)
    2 - image identity columns on images (phash, source_classification,
        verification_status, competition_guid, image_guid, source_url,
        capture_timestamp, mime_type) and analyses.input_sha256
"""

from __future__ import annotations

import datetime as _dt
import logging
import os
from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    select,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2

# Columns added in schema v2, as (table, column, DDL fragment).
V2_COLUMNS = [
    ("images", "phash", "VARCHAR(16)"),
    ("images", "source_classification", "VARCHAR(32)"),
    ("images", "verification_status", "VARCHAR(32)"),
    ("images", "competition_guid", "VARCHAR(64)"),
    ("images", "image_guid", "VARCHAR(64)"),
    ("images", "source_url", "TEXT"),
    ("images", "capture_timestamp", "VARCHAR(64)"),
    ("images", "mime_type", "VARCHAR(64)"),
    ("analyses", "input_sha256", "VARCHAR(64)"),
]


def _utcnow() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    telegram_id: Mapped[Optional[str]] = mapped_column(String(64), unique=True, nullable=True)
    display_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    is_owner: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime, default=_utcnow)


class Competition(Base):
    __tablename__ = "competitions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    competition_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    round_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    title: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    source: Mapped[str] = mapped_column(String(32), default="manual", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="open", nullable=False)
    retrieved_at: Mapped[Optional[_dt.datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime, default=_utcnow)

    images: Mapped[list["ImageRecord"]] = relationship(back_populates="competition")


class ImageRecord(Base):
    __tablename__ = "images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    competition_fk: Mapped[Optional[int]] = mapped_column(ForeignKey("competitions.id"), nullable=True)
    sha256: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    original_path: Mapped[str] = mapped_column(String(512), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    file_format: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    file_size_bytes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    is_full_resolution: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    source: Mapped[str] = mapped_column(String(64), default="upload", nullable=False)
    # -- image identity (schema v2) --
    phash: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    source_classification: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    verification_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    competition_guid: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    image_guid: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    source_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    capture_timestamp: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    mime_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime, default=_utcnow)

    competition: Mapped[Optional[Competition]] = relationship(back_populates="images")
    analyses: Mapped[list["Analysis"]] = relationship(back_populates="image")


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_fk: Mapped[int] = mapped_column(ForeignKey("images.id"), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    # SHA-256 of the exact original bytes analysed, recorded with the result.
    input_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    engine_version: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    models_used: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON list
    best_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    annotated_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime, default=_utcnow)
    completed_at: Mapped[Optional[_dt.datetime]] = mapped_column(DateTime, nullable=True)

    image: Mapped[ImageRecord] = relationship(back_populates="analyses")
    candidates: Mapped[list["Candidate"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan"
    )


class Candidate(Base):
    __tablename__ = "candidates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_fk: Mapped[int] = mapped_column(ForeignKey("analyses.id"), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    x_px: Mapped[int] = mapped_column(Integer, nullable=False)
    y_px: Mapped[int] = mapped_column(Integer, nullable=False)
    x_norm: Mapped[float] = mapped_column(Float, nullable=False)
    y_norm: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    evidence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    contradictory_evidence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    methods: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON list

    analysis: Mapped[Analysis] = relationship(back_populates="candidates")


class SystemLog(Base):
    __tablename__ = "system_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    level: Mapped[str] = mapped_column(String(16), nullable=False)
    component: Mapped[str] = mapped_column(String(64), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime, default=_utcnow)


class IntegrationStatus(Base):
    __tablename__ = "integration_status"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    component: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    state: Mapped[str] = mapped_column(String(32), nullable=False)  # ok | degraded | blocked | error
    detail: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[_dt.datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)


class GroundTruth(Base):
    """Verified ground-truth labels. Only ever populated from a legitimate,
    human-verified source. The system must NEVER invent ground truth."""

    __tablename__ = "ground_truth"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_fk: Mapped[int] = mapped_column(ForeignKey("images.id"), nullable=False)
    x_px: Mapped[int] = mapped_column(Integer, nullable=False)
    y_px: Mapped[int] = mapped_column(Integer, nullable=False)
    verified_by: Mapped[str] = mapped_column(String(128), nullable=False)
    verification_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime, default=_utcnow)


class Database:
    def __init__(self, database_url: str, storage_dir: str = "storage") -> None:
        if database_url.startswith("sqlite:///") and ":memory:" not in database_url:
            path = database_url.replace("sqlite:///", "", 1)
            if path:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.engine = create_engine(database_url, future=True)

    @contextmanager
    def session(self) -> Iterator[Session]:
        with Session(self.engine, expire_on_commit=False) as session:
            yield session

    # -- migrations ---------------------------------------------------------
    def migrate(self) -> int:
        """Apply pending migrations. Returns the resulting schema version."""
        Base.metadata.create_all(self.engine)
        with self.session() as s:
            s.execute(text("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)"))
            s.commit()
            row = s.execute(text("SELECT version FROM schema_version")).first()
            current = int(row[0]) if row else 0
            if current > SCHEMA_VERSION:
                raise RuntimeError(
                    f"database schema v{current} is newer than application "
                    f"schema v{SCHEMA_VERSION}; refusing to downgrade"
                )
            if current < SCHEMA_VERSION:
                self._apply_incremental(s, current)
                s.execute(text("DELETE FROM schema_version"))
                s.execute(text("INSERT INTO schema_version (version) VALUES (:v)"), {"v": SCHEMA_VERSION})
                s.commit()
                log.info("database migrated to schema version %s", SCHEMA_VERSION)
        return SCHEMA_VERSION

    def _apply_incremental(self, session: Session, current: int) -> None:
        """Apply column migrations step by step (SQLite ALTER TABLE ADD COLUMN)."""
        if current < 2:
            for table, column, ddl in V2_COLUMNS:
                try:
                    session.execute(
                        text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
                except Exception:  # noqa: BLE001 - column already exists
                    log.debug("column %s.%s already present", table, column)

    # -- convenience helpers -------------------------------------------------
    def log_event(self, level: str, component: str, message: str) -> None:
        with self.session() as s:
            s.add(SystemLog(level=level, component=component, message=message[:4000]))
            s.commit()

    def set_integration(self, component: str, state: str, detail: str = "") -> None:
        with self.session() as s:
            row = s.execute(
                select(IntegrationStatus).where(IntegrationStatus.component == component)
            ).scalar_one_or_none()
            if row is None:
                s.add(IntegrationStatus(component=component, state=state, detail=detail[:2000]))
            else:
                row.state = state
                row.detail = detail[:2000]
            s.commit()

    def get_integration(self, component: str) -> Optional[IntegrationStatus]:
        with self.session() as s:
            return s.execute(
                select(IntegrationStatus).where(IntegrationStatus.component == component)
            ).scalar_one_or_none()

    def ensure_owner(self, telegram_id: str, display_name: str = "") -> User:
        with self.session() as s:
            user = s.execute(
                select(User).where(User.telegram_id == telegram_id)
            ).scalar_one_or_none()
            if user is None:
                user = User(telegram_id=telegram_id, display_name=display_name, is_owner=True)
                s.add(user)
            else:
                user.is_owner = True
                if display_name:
                    user.display_name = display_name
            s.commit()
            return user
