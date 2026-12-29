"""Shared setup for the retrieval scripts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.db import create_session_factory


def open_sessions() -> sessionmaker[Session]:
    """Connect using DATABASE_URL."""
    return create_session_factory(get_settings().database_url)
