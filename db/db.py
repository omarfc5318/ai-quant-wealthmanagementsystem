"""
db/db.py — SQLAlchemy engine, session helpers, and schema initialiser.
"""

import os
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session

load_dotenv()

_DATABASE_URL = os.environ.get("DATABASE_URL")
if not _DATABASE_URL:
    raise EnvironmentError(
        "DATABASE_URL is not set. Copy .env.example -> .env and fill it in."
    )

_engine = create_engine(
    _DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    echo=False,
)

_SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False)


@contextmanager
def get_session() -> Session:
    """Yield a SQLAlchemy session, committing on success and rolling back on error."""
    session: Session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_engine():
    """Return the shared engine (useful for pandas read_sql / to_sql)."""
    return _engine


def init_db() -> None:
    """Create all tables by executing db/schema.sql against the configured database."""
    schema_path = Path(__file__).parent / "schema.sql"
    sql = schema_path.read_text()

    with _engine.begin() as conn:
        conn.execute(text(sql))

    print("Database initialised — all 6 tables are ready.")


if __name__ == "__main__":
    init_db()
