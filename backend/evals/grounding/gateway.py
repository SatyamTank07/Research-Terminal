"""Every paid call kept on disk, whichever client makes it (production keeps nothing).

Chat, embedding and confidence calls are all POSTs to the AI gateway, so they are kept at that one point, by path and
body: a run whose prompts did not change is replayed for free, and a dry run knows exactly which calls are missing.

A dry run also swaps the gateway's address and key for dummies. Should the SDK ever send in a way this file does not
catch, the call then fails instead of being paid for.
"""

import contextlib
import contextvars
import hashlib
import json
import threading
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Iterator, Set
from unittest.mock import patch

import httpx2  # the client library the OpenAI SDK sends with

from app.database import SessionLocal
from app.models import ADMIN_ROLE, User
from app.services import ai_gateway
from app.services.ai_usage import TEST, calling_agent, charged_to
from app.services.gateway_keys import open_account
from evals.grounding.reports import CACHE_DIR

CHARS_PER_TOKEN = 4
NOWHERE = {"base_url": "http://127.0.0.1:9/v1", "api_key": "dry-run"}  # port 9 answers nothing
REPORT: contextvars.ContextVar[str] = contextvars.ContextVar("report", default="")  # whose report the call is for
NOT_PAID = 402  # the SDK does not retry it, and the agents take their fallback as on any failed call


class KeptPosts:
    """`pay=False` never sends anything: a missing reply is counted and refused."""

    def __init__(self, pay: bool = False, cache_dir: Path = CACHE_DIR / "replies"):
        self.pay = pay
        self.cache_dir = cache_dir
        self.kept = 0
        self.called = 0
        self.unpaid: Counter = Counter()  # model -> input characters
        self.unpaid_calls = 0
        self.unpaid_reports: Set[str] = set()
        self.failed: Dict[str, str] = {}  # call with no good reply, retries included -> the report it was for
        self.errors: Counter = Counter()
        self._lock = threading.Lock()

    def complete(self, report: str = "") -> bool:
        """Every call made for `report` had a real reply. A missing reply that names no report counts against all."""
        missing = self.unpaid_reports | set(self.failed.values())
        return report not in missing and "" not in missing

    @contextlib.contextmanager
    def installed(self) -> Iterator["KeptPosts"]:
        settings = ai_gateway._gateway_kwargs if self.pay else lambda: dict(NOWHERE)
        host = httpx2.URL(settings()["base_url"]).host
        original = httpx2.Client.send

        def send(client: httpx2.Client, request: httpx2.Request, **kwargs) -> httpx2.Response:
            def really_send() -> httpx2.Response:
                return original(client, request, **kwargs)
            if request.method != "POST" or request.url.host != host:
                return really_send()
            return self.answer(request, really_send)

        with patch.object(ai_gateway, "_gateway_kwargs", settings), patch.object(httpx2.Client, "send", send):
            yield self

    def answer(self, request: httpx2.Request, really_send: Callable[[], httpx2.Response]) -> httpx2.Response:
        body = request.read()
        key = hashlib.sha256(request.url.path.encode() + b"\n" + body).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            with self._lock:
                self.kept += 1
            return httpx2.Response(200, headers={"content-type": "application/json"}, content=path.read_bytes(), request=request)
        if not self.pay:
            with self._lock:
                self.unpaid_calls += 1
                self.unpaid_reports.add(REPORT.get())
                self.unpaid[_model(body)] += len(body)
            return httpx2.Response(NOT_PAID, json={"error": {"message": "dry run: this call is not paid for"}}, request=request)
        try:
            response = really_send()
            response.read()
        except Exception as e:
            self._fail(key, type(e).__name__)
            raise
        if response.status_code != 200:
            self._fail(key, str(response.status_code))
            return response
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        with self._lock:
            self.called += 1
            self.failed.pop(key, None)
        return response

    def _fail(self, key: str, why: str) -> None:
        with self._lock:
            self.failed[key] = REPORT.get()
            self.errors[why] += 1

    def describe(self) -> str:
        if self.unpaid_calls:
            models = ", ".join(f"{model} about {chars // CHARS_PER_TOKEN:,} input tokens" for model, chars in self.unpaid.items())
            return (f"at least {self.unpaid_calls} call(s) to pay ({models}); a later step's calls show only once the "
                    f"earlier ones are paid. {self.kept} read from disk.")
        failed = f" {len(self.failed)} call(s) got no reply: {dict(self.errors)}." if self.failed else ""
        return f"{self.called} call(s) made, {self.kept} read from disk.{failed}"


def _model(body: bytes) -> str:
    try:
        return str(json.loads(body).get("model"))
    except (ValueError, AttributeError):
        return "unknown model"


@contextlib.contextmanager
def shown_to_admin(ticker: str, agent: str) -> Iterator[None]:
    """Paid calls inside the block show in the Usage tab of the database in use, as a test run of the admin. Raises
    before anything is paid when there is no admin to show them to."""
    with SessionLocal() as db:
        admin = db.query(User).filter(User.role == ADMIN_ROLE).order_by(User.id).first()
        if admin is None:
            raise RuntimeError("No admin account: paid test calls would stay unseen.")
        account = open_account(db, admin, TEST)
    account.ticker = ticker
    with charged_to(account), calling_agent(agent):
        yield


def balance() -> float:
    """The gateway credit left, in dollars; asking is free."""
    settings = ai_gateway._gateway_kwargs()
    response = httpx2.get(f"{settings['base_url']}/credits", headers={"Authorization": f"Bearer {settings['api_key']}"}, timeout=20)
    response.raise_for_status()
    return float(response.json()["balance"])
