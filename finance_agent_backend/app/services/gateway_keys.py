"""Each person's own AI gateway key: kept encrypted, set by the admin, and used for everything that person starts.

The admin's calls run on the key in .env. Nobody else ever falls back to it: without a key of their own, or without credit
left (credit_service.py), they start no AI call. The key's budget on the gateway's dashboard is the hard stop behind that.
"""

import re
from typing import Optional

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy.orm import Session

from app.config import settings
from app.models import ADMIN_ROLE, User
from app.services import credit_service
from app.services.ai_gateway import API_KEY_ENV, env_api_key
from app.services.ai_usage import CREDIT_USED_UP, AiAccount

SECRET_ENV = "GATEWAY_KEYS_SECRET"
NO_CREDIT = "No credit on your account yet. Ask the admin to add some."
NO_KEY = "Your account has no AI key yet. Ask the admin to set one."
UNREADABLE = "Your AI key can't be read. Ask the admin to set it again."
_KEY = re.compile(r"vck_[A-Za-z0-9_-]{16,200}")


class GatewayKeyError(Exception):
    """The key was refused or is missing; the message is safe to show and never holds the key."""


def _cipher() -> Fernet:
    try:
        return Fernet(settings.GATEWAY_KEYS_SECRET)
    except ValueError:
        raise GatewayKeyError(f"{SECRET_ENV} is missing or not valid in .env (see .env.example).") from None


def _read(user: User) -> Optional[str]:
    """The stored key; None when it was encrypted with another secret."""
    try:
        return _cipher().decrypt(user.gateway_key_encrypted.encode("ascii")).decode("ascii")
    except InvalidToken:
        return None


def set_key(db: Session, user: User, key: str) -> User:
    """Gives a person their own key. A key that already pays for someone else is refused: they would share its budget."""
    key = key.strip()
    if user.role == ADMIN_ROLE:
        raise GatewayKeyError("The admin's calls use the key in .env.")
    if not _KEY.fullmatch(key):
        raise GatewayKeyError("This is not a gateway key. It starts with vck_ and is shown once, when you create it.")
    if key == env_api_key():
        raise GatewayKeyError("This is your own key from .env. Create a separate key with a budget for this person.")
    cipher = _cipher()
    same_ending = db.query(User).filter(User.gateway_key_last4 == key[-4:], User.id != user.id)
    if any(_read(other) == key for other in same_ending):
        raise GatewayKeyError("Another person already uses this key. Create a separate one, so they don't share credit.")
    user.gateway_key_encrypted, user.gateway_key_last4 = cipher.encrypt(key.encode("ascii")).decode("ascii"), key[-4:]
    db.commit()
    return user


def remove_key(db: Session, user: User) -> User:
    """Takes a person's key out of the app. It stays valid on the gateway until it is deleted there."""
    user.gateway_key_encrypted, user.gateway_key_last4 = None, None
    db.commit()
    return user


def open_account(db: Session, user: User, purpose: str) -> AiAccount:
    """The account that one chat turn or upload of this person is charged to. Raises `GatewayKeyError` without credit or
    a key. Credit is checked only here, before the work starts: a report that crosses the limit midway still finishes."""
    if user.role == ADMIN_ROLE:
        if not env_api_key():
            raise GatewayKeyError(f"{API_KEY_ENV} is not set.")
        return AiAccount(user.id, purpose, env_api_key(), is_admin=True)
    state = credit_service.credit_of(db, user).state
    if state == credit_service.NO_CREDIT:
        raise GatewayKeyError(NO_CREDIT)
    if state == credit_service.USED_UP:
        raise GatewayKeyError(CREDIT_USED_UP)
    if not user.gateway_key_encrypted:
        raise GatewayKeyError(NO_KEY)
    key = _read(user)
    if key is None:
        raise GatewayKeyError(UNREADABLE)
    return AiAccount(user.id, purpose, key)
