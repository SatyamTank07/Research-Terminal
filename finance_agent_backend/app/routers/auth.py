"""Logging in and out, and the `current_user` check every other route relies on.

The session code travels in a cookie page scripts cannot read (HttpOnly) and other sites cannot make the browser send
with a change (SameSite=Lax).
"""

from typing import Optional

from fastapi import APIRouter, Cookie, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import User
from app.schemas.auth import Credentials
from app.services import auth_service

# Browsers share cookies between all ports of localhost: without a name of its own, a login in the local app would end the
# login in a Docker app on the same computer
SESSION_COOKIE = "research_terminal_local_session" if settings.LOCAL_MODE else "research_terminal_session"

router = APIRouter(prefix="/auth", tags=["Auth"])


def current_user(
    session_code: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE), db: Session = Depends(get_db)
) -> User:
    """The logged-in user of this request; 401 when there is none."""
    user = auth_service.session_user(db, session_code)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Please log in.")
    return user


def _cookie_options() -> dict:
    return {"key": SESSION_COOKIE, "httponly": True, "samesite": "lax", "secure": settings.SESSION_COOKIE_SECURE, "path": "/"}


def start_login(response: Response, db: Session, user: User) -> dict:
    token = auth_service.start_session(db, user)
    response.set_cookie(value=token, max_age=int(auth_service.SESSION_LIFETIME.total_seconds()), **_cookie_options())
    return user.to_dict()


@router.post("/login")
def log_in(credentials: Credentials, response: Response, db: Session = Depends(get_db)):
    """Logs in with email and password."""
    try:
        user = auth_service.log_in(db, credentials.email, credentials.password)
    except auth_service.AuthError as error:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(error))
    return start_login(response, db, user)


@router.post("/first-password")
def set_first_password(credentials: Credentials, response: Response, db: Session = Depends(get_db)):
    """Sets the password of an added email that has none yet, and logs in."""
    try:
        user = auth_service.set_first_password(db, credentials.email, credentials.password)
    except auth_service.AuthError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error))
    return start_login(response, db, user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def log_out(
    response: Response,
    session_code: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE),
    db: Session = Depends(get_db),
):
    """Ends this browser's login. Works without one too, so a stale page can always log out."""
    auth_service.end_session(db, session_code)
    response.delete_cookie(**_cookie_options())
