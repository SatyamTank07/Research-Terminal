"""Starts the local app: `python -m app.local`, from the backend folder."""

import os
from pathlib import Path

import uvicorn

from app.local.database import start_database
from app.local.port import pick_port

HOME_ENV = "RESEARCH_TERMINAL_HOME"


def data_folder() -> Path:
    """Where the local app keeps everything of its own."""
    return Path(os.getenv(HOME_ENV) or Path.home() / ".research-terminal").expanduser().resolve()


def local_settings(database_url: str) -> dict[str, str]:
    """What the app reads from the environment in local mode; it wins over a developer's .env."""
    return {
        "RESEARCH_TERMINAL_LOCAL": "true",
        "DATABASE_URL": database_url,
        "FRONTEND_ORIGINS": "",  # the page and the API share one address, so no other site may call the API
        "SESSION_COOKIE_SECURE": "false",  # http on this computer only
    }


def main() -> None:
    print("Starting Research Terminal...", flush=True)
    os.environ.update(local_settings(start_database(data_folder() / "database")))
    port = pick_port()
    print(f"Research Terminal runs at http://localhost:{port} (Ctrl+C stops it)", flush=True)
    # Imported by name, after the settings are in place. 127.0.0.1: no other computer can reach it
    uvicorn.run("app.main:app", host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
