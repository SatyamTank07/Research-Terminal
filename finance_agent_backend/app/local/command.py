"""The `research-terminal` command: starts the app on this computer and opens it in the browser."""

import argparse
import ctypes
import logging
import os
import signal
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Callable, List, Optional

from app.local.database import forget_password, start_database
from app.local.errors import LocalAppError
from app.local.port import pick_port
from app.local.running import RunningApp
from app.local.vercel_key import ask_for_key, read_key

HOME_ENV = "RESEARCH_TERMINAL_HOME"
OTHER_START_SECONDS = 60  # how long a second start waits for the first to answer
GOODBYE_SECONDS = 3  # how long an open browser connection may hold up the end; Windows allows 5 for everything
CTRL_C_EVENTS = (0, 1)  # Ctrl+C and Ctrl+Break, which Python handles; the others are closing, logging off, shutting down

logger = logging.getLogger("finance_agent.local")


def data_folder() -> Path:
    """Where the local app keeps everything of its own: key, database and log."""
    folder = Path(os.getenv(HOME_ENV) or Path.home() / ".research-terminal").expanduser().resolve()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder


def local_settings(folder: Path, database_url: str, key: str) -> dict[str, str]:
    """What the app reads from the environment in local mode. No .env is read there."""
    return {
        "RESEARCH_TERMINAL_LOCAL": "true",
        "LOCAL_DATA_DIR": str(folder),
        "LOCAL_LOG_FILE": str(folder / "app.log"),
        "DATABASE_URL": database_url,
        "VERCEL_AI_GATEWAY_API_KEY": key,
        "FRONTEND_ORIGINS": "",  # the page and the API share one address, so no other site may call the API
        "SESSION_COOKIE_SECURE": "false",  # http on this computer only
    }


def _open(url: str, browser: bool) -> None:
    print(f"Research Terminal is open at {url}", flush=True)
    if browser:
        webbrowser.open(url)


def _when_the_window_closes(stop: Callable[[], None]) -> Optional[object]:
    """Windows ends a program as soon as it has been told that its window closes. Staying in that call gives the program
    the seconds it needs to stop its database. The result must be kept for as long as the program runs."""
    def told(event: int) -> bool:
        if event in CTRL_C_EVENTS:
            return False
        stop()
        time.sleep(60)  # Windows, or the end of the program, cuts this short
        return True

    handler = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)(told)
    ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, True)
    return handler


def _run_server(running: RunningApp, browser: bool) -> None:
    import uvicorn  # with the app itself, the slow part of a start

    port = pick_port()
    # Imported by name, after the settings are in place. 127.0.0.1: no other computer can reach it
    server = uvicorn.Server(uvicorn.Config("app.main:app", host="127.0.0.1", port=port, log_config=None, log_level="warning",
                                           timeout_graceful_shutdown=GOODBYE_SECONDS))

    def when_ready() -> None:
        while not server.started:
            if server.should_exit:
                return
            time.sleep(0.1)
        running.announce(port)
        _open(f"http://localhost:{port}", browser)
        print("Keep this window open while you use it. Press Ctrl+C to stop.", flush=True)

    def stop(*_) -> None:
        server.should_exit = True

    # Without these, closing the terminal window or a `kill` would end the program at once and leave the database running
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, stop)
    handler = _when_the_window_closes(stop) if os.name == "nt" else None  # noqa: F841 - Windows calls it
    threading.Thread(target=when_ready, daemon=True).start()
    server.run()


def start(folder: Path, browser: bool) -> None:
    running = RunningApp(folder)
    if not running.claim():
        print("Research Terminal is already running.", flush=True)
        port = running.port(wait_seconds=OTHER_START_SECONDS)
        if port is None:
            raise LocalAppError("It has not finished starting. Look at the other terminal window.")
        return _open(f"http://localhost:{port}", browser)
    try:
        key = read_key(folder) or ask_for_key(folder)
        print("Starting Research Terminal. The first start takes a little longer...", flush=True)
        os.environ.update(local_settings(folder, start_database(folder / "database"), key))
        _run_server(running, browser)
    finally:
        running.release()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="research-terminal", description="Starts Research Terminal on this computer.")
    parser.add_argument("action", nargs="?", choices=["key", "password"],
                        help="key: change the saved Vercel key; password: set a new password when you forgot it")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args(argv)
    try:
        folder = data_folder()
        if args.action == "key":
            ask_for_key(folder)
            print("It is used from the next start of Research Terminal.")
        elif args.action == "password":
            forget_password(start_database(folder / "database"))
            print("Open Research Terminal, or reload its page, to set a new email and password. Your chats and filings are kept.")
        else:
            start(folder, browser=not args.no_browser)
        return 0
    except LocalAppError as error:
        print(error, file=sys.stderr)
    except (KeyboardInterrupt, EOFError):
        print("\nResearch Terminal stopped.")
        return 0
    except Exception as error:
        logger.exception("The local app ended with an error")
        print(f"Research Terminal could not run: {type(error).__name__}: {error}", file=sys.stderr)
    return 1
