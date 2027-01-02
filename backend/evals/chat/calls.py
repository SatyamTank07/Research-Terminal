"""Model calls kept on disk (production never caches), so a re-run pays only for prompts that changed; and a dry run
that counts what a paid run would send."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "chat"
CHARS_PER_TOKEN = 4


class NotPaidYet(RuntimeError):
    """A dry run met a prompt with no kept reply."""


@dataclass
class KeptCalls:
    """Replies by the exact input. `pay=False` never calls the model: it counts the call and raises `NotPaidYet`."""

    pay: bool = False
    cache_dir: Path = CACHE_DIR
    kept: int = 0
    called: int = 0
    unpaid: int = 0
    unpaid_chars: int = field(default=0)

    def get(self, inputs: Any, call: Callable[[], str]) -> str:
        text = json.dumps(inputs, sort_keys=True, default=str)
        path = self.cache_dir / f"{hashlib.sha256(text.encode('utf-8')).hexdigest()}.json"
        if path.exists():
            self.kept += 1
            return json.loads(path.read_text(encoding="utf-8"))["reply"]
        if not self.pay:
            self.unpaid += 1
            self.unpaid_chars += len(text)
            raise NotPaidYet(path.name)
        reply = call()
        self.called += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"reply": reply}), encoding="utf-8")
        return reply

    def describe(self) -> str:
        if not self.pay:
            return (f"{self.unpaid} call(s) to pay, about {self.unpaid_chars // CHARS_PER_TOKEN:,} input tokens "
                    f"({self.kept} already kept); a repair call may be added per question.")
        return f"{self.called} call(s) made, {self.kept} read from disk."


def saved_text(path: Path) -> Optional[Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
