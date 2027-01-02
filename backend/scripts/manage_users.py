"""Manages who can log in: the admin's own email and password, and the people added by email.

Usage (inside the backend container; -it is needed to type a password):
    docker exec -it research_terminal_backend python scripts/manage_users.py set-admin owner@example.com
    docker exec research_terminal_backend python scripts/manage_users.py add person@example.com --name "Their Name"
    docker exec research_terminal_backend python scripts/manage_users.py list
    docker exec research_terminal_backend python scripts/manage_users.py reset person@example.com
    docker exec research_terminal_backend python scripts/manage_users.py disable person@example.com
    docker exec research_terminal_backend python scripts/manage_users.py enable person@example.com
"""

import argparse
import getpass
import os
import sys
from typing import List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sqlalchemy.orm import Session  # noqa: E402

from app.database import SessionLocal  # noqa: E402
from app.models import User  # noqa: E402
from app.services import auth_service  # noqa: E402


def _ask_password() -> str:
    """Asked for, never an argument: arguments stay in the shell history."""
    password = getpass.getpass("New admin password: ")
    if getpass.getpass("Again: ") != password:
        raise auth_service.AuthError("The two passwords differ.")
    return password


def _state(user: User) -> str:
    if not user.is_active:
        return "switched off"
    return "active" if user.password_hash else "no password yet"


def run(db: Session, args: argparse.Namespace) -> str:
    if args.command == "list":
        users = db.query(User).order_by(User.id).all()
        return "\n".join(f"{u.id:>4}  {u.role:<6} {_state(u):<16} {u.email or '-'}" for u in users)
    if args.command == "set-admin":
        return f"{auth_service.set_admin(db, args.email, _ask_password()).email} is the admin."
    if args.command == "add":
        return f"Added {auth_service.add_user(db, args.email, args.name).email}. They set a password at their first login."
    if args.command == "reset":
        return f"{auth_service.reset_password(db, args.email).email} is logged out and sets a new password next time."
    user = auth_service.set_active(db, args.email, args.command == "enable")
    return f"{user.email} is switched {'on' if user.is_active else 'off'}."


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Show every user")
    for name, text in (("set-admin", "Set the admin's email and password"), ("add", "Add a person by email"),
                       ("reset", "Remove a person's password"), ("disable", "Switch a person off"),
                       ("enable", "Switch a person on")):
        command = commands.add_parser(name, help=text)
        command.add_argument("email")
        if name == "add":
            command.add_argument("--name", help="Full name")
    args = parser.parse_args(argv)

    db = SessionLocal()
    try:
        print(run(db, args))
        return 0
    except auth_service.AuthError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
