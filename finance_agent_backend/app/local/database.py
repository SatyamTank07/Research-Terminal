"""The PostgreSQL that comes with the local app. It keeps its data in one folder and never touches another PostgreSQL."""

import logging
import os
from pathlib import Path

from sqlalchemy import create_engine, text

from app.local.errors import LocalAppError
from app.local.windows import let_postgres_take_any_folder

DATABASE_NAME = "research_terminal"


def start_database(folder: Path) -> str:
    """Starts the database in `folder`, created at the first start, and returns its address. It stops with the program."""
    import pixeltable_pgserver  # only the local app has it (requirements-local.txt)

    if os.name != "nt" and any(character.isspace() for character in str(folder)):
        # pixeltable-pgserver hands the folder to PostgreSQL unquoted
        raise LocalAppError(f"The database folder may not have a space in its path: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        let_postgres_take_any_folder()
    problems = logging.FileHandler(folder.parent / "database-problems.log", encoding="utf-8", delay=True)
    problems.setLevel(logging.ERROR)
    log = logging.getLogger("pixeltable_pgserver")
    log.addHandler(problems)  # without a handler its errors fill the terminal
    try:
        server = pixeltable_pgserver.get_server(folder)
    except LocalAppError:
        raise
    except Exception as error:
        log.exception("The database could not start")
        raise LocalAppError(f"The database could not start. The reason is at the end of {problems.baseFilename}") from error
    finally:
        log.removeHandler(problems)
        problems.close()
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


def forget_password(url: str) -> None:
    """Takes the password off the account and ends its logins: the next page asks for a new one. Everything else stays."""
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            if conn.execute(text("SELECT to_regclass('login_sessions')")).scalar() is None:
                raise LocalAppError("There is no account yet. Run research-terminal to create one.")
            conn.execute(text("UPDATE users SET password_hash = NULL, failed_logins = 0, locked_until = NULL"))
            conn.execute(text("DELETE FROM login_sessions"))
    finally:
        engine.dispose()
