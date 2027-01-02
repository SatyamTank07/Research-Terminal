"""The person's own Vercel AI Gateway key: asked for once in the terminal, checked, and kept on their computer."""

import getpass
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, Optional

import httpx

from app.local.errors import LocalAppError

# Reading the balance costs nothing and needs a working key
BALANCE_URL = "https://ai-gateway.vercel.sh/v1/credits"
KEYS_PAGE = "https://vercel.com/d?to=%2F%5Bteam%5D%2F%7E%2Fai-gateway%2Fapi-keys%3FshowCreateKeyModal"
TRIES = 5

ASK = f"""
Research Terminal needs your own Vercel AI Gateway key. Each report is paid from your Vercel credit.
  1. Open this page, sign in and create a key:
     {KEYS_PAGE}
  2. Copy the key. It starts with vck_ and is shown only once.
  3. Paste it here and press Enter. Nothing shows while you paste.
"""


class KeyRefused(Exception):
    """Vercel does not know the key."""


def _file(folder: Path) -> Path:
    return folder / "vercel-key"


def read_key(folder: Path) -> Optional[str]:
    try:
        return _file(folder).read_text(encoding="utf-8").strip() or None
    except FileNotFoundError:
        return None


def save_key(folder: Path, key: str) -> None:
    """Only this person's account on the computer can read the file, from the moment it exists."""
    new = _file(folder).with_suffix(".new")
    new.unlink(missing_ok=True)
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        file.write(key + "\n")
    new.replace(_file(folder))


def credit_left(key: str) -> Optional[Decimal]:
    """The dollars left on the key's account; None when Vercel accepts the key but the amount cannot be read."""
    try:
        reply = httpx.get(BALANCE_URL, headers={"Authorization": f"Bearer {key}"}, timeout=15)
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        raise LocalAppError("Vercel could not be reached. Check your internet connection and try again.") from error
    if reply.status_code in (401, 403):
        raise KeyRefused
    if reply.status_code != 200:
        raise LocalAppError(f"Vercel could not check the key just now (error {reply.status_code}). Try again in a few minutes.")
    try:
        return Decimal(str(reply.json()["balance"]))
    except (ValueError, KeyError, TypeError, InvalidOperation):
        return None


def ask_for_key(folder: Path, ask: Callable[[str], str] = getpass.getpass) -> str:
    """Asks until Vercel accepts a key, then saves it."""
    print(ASK, flush=True)
    for _ in range(TRIES):
        key = ask("Vercel key: ").strip()
        if not key.startswith("vck_") or not key.isascii() or any(character.isspace() for character in key):
            print("That is not a Vercel AI Gateway key. It starts with vck_ and has no spaces.", flush=True)
            continue
        try:
            credit = credit_left(key)
        except KeyRefused:
            print("Vercel did not accept this key. Copy it again, or create a new one.", flush=True)
            continue
        save_key(folder, key)
        print("The key works and is saved on this computer." + (f" Credit left: ${credit:.2f}." if credit is not None else ""))
        if credit is not None and credit <= 0:
            print("Add credit on Vercel before you ask for a report.")
        return key
    raise LocalAppError("No working key was given. Run research-terminal again when you have one.")
