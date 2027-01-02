"""Decision replies kept on disk for evals (production never caches), so a re-run calls only what changed.

Lives apart from `calibration.py` so the scorecard can use it without importing the calibration set.
"""

import hashlib
import json
from pathlib import Path
from typing import Optional

from app.agents.shared.llm_call import complete_once
from app.agents.specialized.financial_auditor.context.tagged.decide import MAX_TOKENS

CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "decisions"
LLM_CACHE_DIR = CACHE_DIR / "llm"


class LlmFailed(RuntimeError):
    """The strong model's call failed, with and without JSON mode."""


def cached_llm(model: str, prompt: str, *, llm=complete_once, cache_dir: Optional[Path] = LLM_CACHE_DIR) -> str:
    """One decision reply, kept on disk by model and prompt. A model that rejects JSON mode is asked again in plain
    text (the same reader finds the JSON object in it)."""
    path = None
    if cache_dir is not None:
        path = cache_dir / (hashlib.sha256(json.dumps([model, prompt]).encode("utf-8")).hexdigest() + ".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["reply"]
    try:
        reply = llm(model, prompt, max_tokens=MAX_TOKENS, json_mode=True)
    except Exception:
        try:
            reply = llm(model, prompt, max_tokens=MAX_TOKENS)
        except Exception as exc:
            raise LlmFailed(f"{type(exc).__name__}: {str(exc)[:200]}") from exc
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": model, "reply": reply}), encoding="utf-8")
    return reply


def cached(llm=complete_once, cache_dir: Optional[Path] = LLM_CACHE_DIR):
    """An `llm` for the decision step that reads and writes the cache (the step's own settings are the cache's)."""
    return lambda model, prompt, **_: cached_llm(model, prompt, llm=llm, cache_dir=cache_dir)
