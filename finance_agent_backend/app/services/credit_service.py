"""Each person's prepaid credit: what the admin added, what their AI calls cost, and what is left.

Entries are only ever added: a typing mistake is corrected with a minus entry, so it always shows who paid what and when.
The admin has no credit and no limit.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, Iterable, List, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models import ADMIN_ROLE, AiCall, CreditEntry, User

WARN_AT = Decimal("0.8")  # share of the credit used since the latest top-up
MAX_ENTRY = Decimal("1000")  # catches a slipped decimal point

NO_CREDIT = "none"  # nothing was ever added
FINE = "fine"
LOW = "low"
USED_UP = "used_up"


class CreditError(Exception):
    """The entry was refused; the message is safe to show."""


@dataclass(frozen=True)
class Credit:
    """Amounts in dollars. `spent_before` is what was spent until the latest top-up."""

    added: Decimal = Decimal(0)
    spent: Decimal = Decimal(0)
    spent_before: Decimal = Decimal(0)

    @property
    def left(self) -> Decimal:
        return self.added - self.spent

    def to_dict(self) -> dict:
        return {"credit_usd": float(self.added), "left_usd": float(self.left), "state": self.state}

    @property
    def state(self) -> str:
        """The warning counts from what was there after the latest top-up. Counted over everything ever paid, a person
        who paid $100 in all would be warned with $20 left, even right after a top-up."""
        if self.left <= 0:
            return USED_UP if self.added > 0 else NO_CREDIT
        after_top_up = self.added - self.spent_before
        return LOW if self.spent - self.spent_before >= WARN_AT * after_top_up else FINE


def credits_of(db: Session, user_ids: Iterable[int]) -> Dict[int, Credit]:
    """The credit of each of these people."""
    ids = list(user_ids)
    added = dict(db.query(CreditEntry.user_id, func.sum(CreditEntry.amount_usd))
                 .filter(CreditEntry.user_id.in_(ids)).group_by(CreditEntry.user_id))
    top_up = (db.query(CreditEntry.user_id, func.max(CreditEntry.created_at).label("at"))
              .filter(CreditEntry.amount_usd > 0).group_by(CreditEntry.user_id).subquery())
    spent = {user_id: (total, before) for user_id, total, before in
             db.query(AiCall.user_id, func.sum(AiCall.cost_usd),
                      func.sum(AiCall.cost_usd).filter(AiCall.created_at <= top_up.c.at))
             .outerjoin(top_up, top_up.c.user_id == AiCall.user_id)
             .filter(AiCall.user_id.in_(ids)).group_by(AiCall.user_id)}
    zero = Decimal(0)
    return {user_id: Credit(added.get(user_id, zero), *(amount or zero for amount in spent.get(user_id, (zero, zero))))
            for user_id in ids}


def credit_of(db: Session, user: User) -> Credit:
    return credits_of(db, [user.id])[user.id]


def add_entry(db: Session, user: User, amount: Decimal, note: Optional[str] = None) -> CreditEntry:
    """Adds credit, or takes some back with a minus amount."""
    if user.role == ADMIN_ROLE:
        raise CreditError("The admin's calls are not limited, so there is no credit to add.")
    if not amount.is_finite() or amount == 0 or amount != round(amount, 2):
        raise CreditError("Enter an amount in dollars and cents, for example 10 or 7.50.")
    if abs(amount) > MAX_ENTRY:
        raise CreditError(f"One entry can be at most ${MAX_ENTRY}.")
    if credit_of(db, user).added + amount < 0:
        raise CreditError("This takes back more than was ever added.")
    entry = CreditEntry(user_id=user.id, amount_usd=amount, note=(note or "").strip() or None)
    db.add(entry)
    db.commit()
    return entry


def entries_of(db: Session, user: User) -> List[CreditEntry]:
    """Every entry of this person, newest first."""
    return (db.query(CreditEntry).filter(CreditEntry.user_id == user.id)
            .order_by(CreditEntry.created_at.desc(), CreditEntry.id.desc()).all())
