"""The admin page's routes: who can log in, and the AI key and credit of each person. Only the admin may call them."""

from typing import Callable, List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ADMIN_ROLE, User
from app.routers.auth import current_user
from app.schemas.admin import GatewayKey, NewCredit, NewUser, UserSwitch
from app.services import auth_service, credit_service, gateway_keys


def require_admin(user: User = Depends(current_user)) -> None:
    if user.role != ADMIN_ROLE:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only the admin can do this.")


router = APIRouter(prefix="/admin/users", tags=["Admin"], dependencies=[Depends(require_admin)])


def _rows(db: Session, users: List[User]) -> List[dict]:
    """What the page shows of each person. The admin has no credit: their calls are not limited."""
    credits = credit_service.credits_of(db, [user.id for user in users])
    return [{**user.to_dict(), "has_password": user.password_hash is not None,
             "gateway_key_last4": user.gateway_key_last4, "spent_usd": float(credits[user.id].spent),
             "credit": None if user.role == ADMIN_ROLE else credits[user.id].to_dict()}
            for user in users]


def _change(db: Session, change: Callable[[], User]) -> dict:
    try:
        return _rows(db, [change()])[0]
    except (auth_service.AuthError, gateway_keys.GatewayKeyError) as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error))


def _user(db: Session, user_id: int) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return user


def _email_of(db: Session, user_id: int) -> str:
    email = _user(db, user_id).email
    if email is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return email


@router.get("")
def list_users(db: Session = Depends(get_db)):
    """Every user, the admin first and then the newest."""
    users = db.query(User).order_by(User.role != ADMIN_ROLE, User.created_at.desc(), User.id.desc()).all()
    return _rows(db, users)


@router.post("", status_code=status.HTTP_201_CREATED)
def add_user(new: NewUser, db: Session = Depends(get_db)):
    """Adds a person by email; they set their own password at their first login."""
    return _change(db, lambda: auth_service.add_user(db, new.email, (new.full_name or "").strip() or None))


@router.patch("/{user_id}")
def switch_user(user_id: int, switch: UserSwitch, db: Session = Depends(get_db)):
    """Switches a person on or off. Off logs them out everywhere; their chats are kept."""
    email = _email_of(db, user_id)
    return _change(db, lambda: auth_service.set_active(db, email, switch.is_active))


@router.post("/{user_id}/reset-password")
def reset_password(user_id: int, db: Session = Depends(get_db)):
    """Removes a person's password and logs them out; they set a new one as on their first login."""
    email = _email_of(db, user_id)
    return _change(db, lambda: auth_service.reset_password(db, email))


@router.put("/{user_id}/gateway-key")
def set_gateway_key(user_id: int, new: GatewayKey, db: Session = Depends(get_db)):
    """Sets or replaces the AI key a person's calls run on. Only its last 4 characters are ever shown again."""
    user = _user(db, user_id)
    return _change(db, lambda: gateway_keys.set_key(db, user, new.key.get_secret_value()))


@router.delete("/{user_id}/gateway-key")
def remove_gateway_key(user_id: int, db: Session = Depends(get_db)):
    """Takes a person's AI key out of the app; they can start no AI call until a new one is set."""
    user = _user(db, user_id)
    return _change(db, lambda: gateway_keys.remove_key(db, user))


@router.get("/{user_id}/credit")
def list_credit_entries(user_id: int, db: Session = Depends(get_db)):
    """Every top-up and correction of a person, newest first."""
    return [entry.to_dict() for entry in credit_service.entries_of(db, _user(db, user_id))]


@router.post("/{user_id}/credit", status_code=status.HTTP_201_CREATED)
def add_credit(user_id: int, new: NewCredit, db: Session = Depends(get_db)):
    """Adds credit a person paid for, or corrects a mistake with a minus amount."""
    user = _user(db, user_id)
    try:
        credit_service.add_entry(db, user, new.amount_usd, new.note)
    except credit_service.CreditError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error))
    return _rows(db, [user])[0]
