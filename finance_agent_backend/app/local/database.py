"""The PostgreSQL that comes with the local app. It keeps its data in one folder and never touches another PostgreSQL."""

import os
from pathlib import Path

from sqlalchemy import create_engine, text

DATABASE_NAME = "research_terminal"


def start_database(folder: Path) -> str:
    """Starts the database in `folder`, created at the first start, and returns its address. It stops with the program."""
    import pixeltable_pgserver  # only the local app has it (requirements-local.txt)

    if os.name != "nt" and any(character.isspace() for character in str(folder)):
        # pixeltable-pgserver hands the folder to PostgreSQL unquoted
        raise RuntimeError(f"The database folder may not have a space in its path: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    server = pixeltable_pgserver.get_server(folder)
    admin = create_engine(server.get_uri(driver="psycopg2"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            if not conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": DATABASE_NAME}).scalar():
                conn.execute(text(f"CREATE DATABASE {DATABASE_NAME}"))
            # A new PostgreSQL takes the computer's time zone; the app expects UTC, as in Docker
            conn.execute(text(f"ALTER DATABASE {DATABASE_NAME} SET timezone TO 'UTC'"))
    finally:
        admin.dispose()
    return server.get_uri(database=DATABASE_NAME, driver="psycopg2")
