"""What the local app does differently on Windows."""

import ctypes
import os
import time
from pathlib import Path
from typing import Callable

from app.local.errors import LocalAppError

CTRL_C_EVENTS = (0, 1)  # Ctrl+C and Ctrl+Break, which Python handles; the others are closing, logging off, shutting down


def when_the_window_closes(stop: Callable[[], None]) -> object:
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


def _plain_path(path: str) -> str:
    """The same folder or file in the short form that Windows keeps beside a name, which has plain letters only."""
    if path.isascii() or not Path(path).exists():
        return path
    short = ctypes.create_unicode_buffer(32768)
    ctypes.windll.kernel32.GetShortPathNameW(path, short, len(short))
    if not short.value or not short.value.isascii():
        raise LocalAppError(f"Research Terminal cannot use the letters in {path}. Run these two lines in PowerShell, then "
                            "install again:\n  setx RESEARCH_TERMINAL_HOME C:\\ResearchTerminal\n"
                            "  $env:RESEARCH_TERMINAL_HOME = 'C:\\ResearchTerminal'")
    return short.value


def let_live_prices_connect() -> None:
    """curl, which fetches the live prices, cannot open its list of certificates in such a folder either."""
    import certifi

    if not any(os.getenv(name) for name in ("SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE")):  # a company's own
        os.environ["CURL_CA_BUNDLE"] = _plain_path(certifi.where())


def let_postgres_take_any_folder() -> None:
    """PostgreSQL's programs cannot open, or print in UTF-8, a path with letters such as é, and the user folder carries
    the person's name. So they get plain paths. And English sorting: the name of some Windows languages has such letters too."""
    from pixeltable_pgserver import postgres_server

    run = postgres_server.pgexec
    if getattr(run, "takes_any_folder", False):
        return

    def run_with_plain_paths(command, args, bin_path, **options):
        args = [_plain_path(arg) for arg in args]
        if command == "initdb":
            args.append("--locale=en-US")
        return run(command, args, bin_path=Path(_plain_path(str(bin_path))), **options)

    run_with_plain_paths.takes_any_folder = True
    postgres_server.pgexec = run_with_plain_paths
