from fastapi import APIRouter, Depends

from app.models import User
from app.routers.auth import current_user

router = APIRouter(prefix="/user", tags=["User"])


@router.get("/me")
def get_current_user(user: User = Depends(current_user)):
    """Returns the profile of the logged-in user."""
    return user.to_dict()
