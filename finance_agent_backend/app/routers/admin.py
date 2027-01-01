"""The admin page's routes: who can log in, and the AI key each person's calls run on. Only the admin may call them."""

from typing import Callable, List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ADMIN_ROLE, AiCall, User
from app.routers.auth import current_user
from app.schemas.admin import GatewayKey, NewUser, UserSwitch
from app.services import auth_service, gateway_keys


def require_admin(user: User = Depends(current_user)) -> None:
    if user.role != ADMIN_ROLE:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only the admin can do this.")


router = APIRouter(prefix="/admin/users", tags=["Admin"], dependencies=[Depends(require_admin)])


def _rows(db: Session, users: List[User]) -> List[dict]:
    """What the page shows of each person; `spent_usd` is the cost of all their AI calls so far."""
    spent = dict(db.query(AiCall.user_id, func.sum(AiCall.cost_usd))
                 .filter(AiCall.user_id.in_([user.id for user in users])).group_by(AiCall.user_id))
    return [{**user.to_dict(), "has_password": user.password_hash is not None,
             "gateway_key_last4": user.gateway_key_last4, "spent_usd": float(spent.get(user.id) or 0)}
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
