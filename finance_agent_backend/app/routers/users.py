from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ADMIN_ROLE, User
from app.routers.auth import current_user
from app.services import credit_service

router = APIRouter(prefix="/user", tags=["User"])


@router.get("/me")
def get_current_user(user: User = Depends(current_user)):
    """Returns the profile of the logged-in user."""
    return user.to_dict()


@router.get("/credit")
def get_own_credit(user: User = Depends(current_user), db: Session = Depends(get_db)):
    """The logged-in person's own credit; null for the admin, whose calls are not limited."""
    return None if user.role == ADMIN_ROLE else credit_service.credit_of(db, user).to_dict()
