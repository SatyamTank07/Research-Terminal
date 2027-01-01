from typing import Optional

from pydantic import BaseModel, Field


class NewUser(BaseModel):
    email: str = Field(..., max_length=120)
    full_name: Optional[str] = Field(default=None, max_length=100)


class UserSwitch(BaseModel):
    is_active: bool
