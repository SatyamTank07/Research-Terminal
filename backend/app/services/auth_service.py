"""Accounts, passwords and login sessions.

An admin adds a person's email; the person sets their own password once, then logs in with both. The admin's password is
only ever set from the command line (scripts/manage_users.py), so nobody can claim that account from the login page. The
app on one person's computer is the exception: its owner sets it on the first page (app/local/account.py).
"""

import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models import ADMIN_ROLE, LoginSession, User

MIN_PASSWORD_LENGTH = 10
MAX_PASSWORD_LENGTH = 200  # hashing cost grows with the length of what a stranger sends
MAX_FAILED_LOGINS = 5
LOCK_TIME = timedelta(minutes=15)
SESSION_LIFETIME = timedelta(days=30)

# scrypt cost (OWASP's 32 MB setting): about 0.1 s and 32 MB per password check.
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**15, 8, 3
_SCRYPT_MAX_MEMORY = 64 * 1024 * 1024
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")

# One message per form, whatever went wrong: a different one would tell a stranger which emails have an account.
LOGIN_REFUSED = "Wrong email or password. After 5 wrong tries an account is locked for 15 minutes."
FIRST_PASSWORD_REFUSED = "This email can't set a password here. Ask the admin to add it, or log in if you already have one."


class AuthError(Exception):
    """The request was refused; the message is safe to show to the person."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, maxmem=_SCRYPT_MAX_MEMORY, dklen=32)


def hash_password(password: str) -> str:
    """`scrypt$n$r$p$salt$hash`: the cost is stored with each hash, so it can be raised later without a reset."""
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt, _SCRYPT_N, _SCRYPT_R, _SCRYPT_P)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def password_matches(password: str, stored: str) -> bool:
    _, n, r, p, salt, digest = stored.split("$")
    return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt), int(n), int(r), int(p)), bytes.fromhex(digest))


# Checked when an email has no password, so that answer takes as long as a wrong password does.
_NO_PASSWORD = hash_password(secrets.token_hex(16))


def check_new_password(password: str) -> None:
    if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
        raise AuthError(f"A password needs {MIN_PASSWORD_LENGTH} to {MAX_PASSWORD_LENGTH} characters.")


def normalize_email(email: str) -> str:
    return email.strip().lower()


def find_user(db: Session, email: str, *, for_update: bool = False) -> Optional[User]:
    """The user with this email, in any letter case. `for_update` makes parallel tries on one account wait in line."""
    query = db.query(User).filter(func.lower(User.email) == normalize_email(email))
    return (query.with_for_update() if for_update else query).first()


def log_in(db: Session, email: str, password: str) -> User:
    """The user, when the password is right. Raises `AuthError` otherwise, and counts the wrong try."""
    user = find_user(db, email, for_update=True)
    stored = user.password_hash if user else None
    right = len(password) <= MAX_PASSWORD_LENGTH and password_matches(password, stored or _NO_PASSWORD)
    if user is None or stored is None or not user.is_active or (user.locked_until and user.locked_until > _now()):
        db.rollback()
        raise AuthError(LOGIN_REFUSED)
    if not right:
        user.failed_logins += 1
        if user.failed_logins >= MAX_FAILED_LOGINS:
            user.failed_logins, user.locked_until = 0, _now() + LOCK_TIME
        db.commit()
        raise AuthError(LOGIN_REFUSED)
    user.failed_logins, user.locked_until = 0, None
    db.commit()
    return user


def set_first_password(db: Session, email: str, password: str) -> User:
    """Sets the password of an added email that has none yet. Never the admin's."""
    check_new_password(password)
    user = find_user(db, email, for_update=True)
    if user is None or user.password_hash is not None or not user.is_active or user.role == ADMIN_ROLE:
        db.rollback()
        raise AuthError(FIRST_PASSWORD_REFUSED)
    user.password_hash = hash_password(password)
    db.commit()
    return user


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def start_session(db: Session, user: User) -> str:
    """Starts a login and returns its session code, which is stored nowhere else. Clears the user's expired logins."""
    db.query(LoginSession).filter(LoginSession.user_id == user.id, LoginSession.expires_at <= _now()).delete()
    token = secrets.token_urlsafe(32)
    db.add(LoginSession(token_hash=_token_hash(token), user_id=user.id, expires_at=_now() + SESSION_LIFETIME))
    db.commit()
    return token


def session_user(db: Session, token: Optional[str]) -> Optional[User]:
    """The active user this session code belongs to; None when it is missing, unknown, expired or switched off."""
    if not token:
        return None
    return (
        db.query(User)
        .join(LoginSession, LoginSession.user_id == User.id)
        .filter(LoginSession.token_hash == _token_hash(token), LoginSession.expires_at > _now(), User.is_active.is_(True))
        .first()
    )


def end_session(db: Session, token: Optional[str]) -> None:
    if token:
        db.query(LoginSession).filter(LoginSession.token_hash == _token_hash(token)).delete()
        db.commit()


def _end_all_sessions(db: Session, user: User) -> None:
    db.query(LoginSession).filter(LoginSession.user_id == user.id).delete()


def add_user(db: Session, email: str, full_name: Optional[str] = None) -> User:
    """Adds a person by email; they set their own password at their first login."""
    email = normalize_email(email)
    if not _EMAIL.fullmatch(email):
        raise AuthError(f"'{email}' is not an email address.")
    if find_user(db, email):
        raise AuthError(f"{email} is already added.")
    # The username goes into usage traces kept by an outside service, so it never holds the email.
    user = User(username=f"user-{secrets.token_hex(4)}", email=email, full_name=full_name, is_active=True)
    db.add(user)
    db.commit()
    return user


def _person(db: Session, email: str) -> User:
    """A user the admin manages: not the admin account itself, which would lock the owner out."""
    user = find_user(db, email)
    if user is None:
        raise AuthError(f"{normalize_email(email)} is not added.")
    if user.role == ADMIN_ROLE:
        raise AuthError("This is the admin account. Use set-admin to change its email or password.")
    return user


def reset_password(db: Session, email: str) -> User:
    """Removes the password and ends every login; the person sets a new one as on their first login."""
    user = _person(db, email)
    user.password_hash, user.failed_logins, user.locked_until = None, 0, None
    _end_all_sessions(db, user)
    db.commit()
    return user


def set_active(db: Session, email: str, active: bool) -> User:
    """Switches a user on or off. Off ends every login; chats and reports are kept."""
    user = _person(db, email)
    user.is_active = active
    if not active:
        _end_all_sessions(db, user)
    db.commit()
    return user


def set_admin(db: Session, email: str, password: str) -> User:
    """Gives the admin account this email and password, and ends its logins."""
    email = normalize_email(email)
    if not _EMAIL.fullmatch(email):
        raise AuthError(f"'{email}' is not an email address.")
    check_new_password(password)
    admin = db.query(User).filter(User.role == ADMIN_ROLE).order_by(User.id).first()
    if admin is None:
        raise AuthError("There is no admin account yet. Start the backend once: it creates one.")
    holder = find_user(db, email)
    if holder is not None and holder.id != admin.id:
        raise AuthError(f"{email} already belongs to another user.")
    admin.email, admin.password_hash, admin.is_active = email, hash_password(password), True
    admin.failed_logins, admin.locked_until = 0, None
    _end_all_sessions(db, admin)
    db.commit()
    return admin
