from decimal import Decimal
from typing import Optional

from pydantic import BaseModel, Field, SecretStr


class NewUser(BaseModel):
    email: str = Field(..., max_length=120)
    full_name: Optional[str] = Field(default=None, max_length=100)


class UserSwitch(BaseModel):
    is_active: bool


class GatewayKey(BaseModel):
    key: SecretStr  # checked by the service: a schema error would repeat the key in its answer


class NewCredit(BaseModel):
    amount_usd: Decimal  # a minus amount corrects a mistake
    note: Optional[str] = Field(default=None, max_length=200)
