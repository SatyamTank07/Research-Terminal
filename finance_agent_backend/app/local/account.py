"""The "Create your account" screen of the local app: the first person to open it on this computer owns the app.

These routes are added in local mode only. On a server they do not exist, so nobody can claim the admin account there.
"""

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ADMIN_ROLE, User
from app.routers.auth import start_login
from app.schemas.auth import Credentials
from app.services import auth_service

THIS_COMPUTER = ("127.0.0.1", "::1")
ACCOUNT_EXISTS = "This app already has an account. Log in with it."


def from_this_computer(request: Request) -> None:
    """A second lock: should local mode ever run behind a proxy or on an open port, others still cannot get in here."""
    if request.client is None or request.client.host not in THIS_COMPUTER:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only possible on the computer the app runs on.")


router = APIRouter(prefix="/local/account", tags=["Local account"], dependencies=[Depends(from_this_computer)])


def _owner(db: Session):
    return db.query(User).filter(User.role == ADMIN_ROLE).order_by(User.id)


@router.get("")
def account_exists(db: Session = Depends(get_db)) -> dict:
    owner = _owner(db).first()
    return {"exists": owner is not None and owner.password_hash is not None}


@router.post("")
def create_account(credentials: Credentials, response: Response, db: Session = Depends(get_db)) -> dict:
    """Gives the app's one account its email and password, and logs in. Works until there is a password."""
    owner = _owner(db).with_for_update().first()  # two open tabs wait in line: only the first one creates it
    if owner is not None and owner.password_hash is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=ACCOUNT_EXISTS)
    try:
        owner = auth_service.set_admin(db, credentials.email, credentials.password)
    except auth_service.AuthError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error))
    owner.full_name = None  # the stand-in name of the first user; the page then shows the email
    db.commit()
    return start_login(response, db, owner)
