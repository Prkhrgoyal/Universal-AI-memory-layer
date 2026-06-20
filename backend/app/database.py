import os
from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
db_path = Path(os.environ.get("MEMORY_LAYER_DB_PATH", DEFAULT_DATA_DIR / "memory_layer.sqlite3"))
db_path.parent.mkdir(parents=True, exist_ok=True)
DATABASE_URL = f"sqlite:///{db_path}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    from app import models

    Base.metadata.create_all(bind=engine)
    # This project intentionally has no migration dependency. Add the column
    # for existing local installations created before session summaries existed.
    columns = {column["name"] for column in inspect(engine).get_columns("sessions")}
    if "summary" not in columns:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE sessions ADD COLUMN summary TEXT"))
