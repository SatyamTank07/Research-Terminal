"""The answer key read from a filing's original HTML (items, statements, tagged tables), parsed once and cached.

Reading one 10-K's HTML three ways takes about 40 seconds and the HTML never changes between runs, while the stored
side does; so the parsed key is cached under evals/.cache/html_answer_keys/. The cache key is the HTML's bytes plus the
readers' source code, so a changed filing or a changed reader is parsed again, never served stale.
"""

import hashlib
import inspect
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from evals.ingestion import html_pages, html_pointers, html_sections, html_statements, html_tables
from evals.ingestion.html_sections import read_sections
from evals.ingestion.html_statements import read_statements
from evals.ingestion.html_tables import read_tables

CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "html_answer_keys"


@dataclass(frozen=True)
class AnswerKey:
    sections: Any  # read_sections(html)
    statements: Dict[str, Any]  # read_statements(html)
    tables: List[Any]  # read_tables(html)


def _readers_source() -> bytes:
    return b"".join(inspect.getsource(reader).encode() for reader in (html_pages, html_pointers, html_sections, html_statements, html_tables))


def read_answer_key(html: Path) -> AnswerKey:
    """The filing's answer key, from the cache when this HTML was already read by these readers."""
    digest = hashlib.sha1(html.read_bytes() + _readers_source()).hexdigest()
    cached = CACHE_DIR / f"{html.stem}-{digest[:16]}.pkl"
    if cached.exists():
        return pickle.loads(cached.read_bytes())
    key = AnswerKey(read_sections(html), read_statements(html), read_tables(html))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Write then rename, so a run cut off halfway never leaves a broken cache file behind.
    partial = cached.with_suffix(".partial")
    partial.write_bytes(pickle.dumps(key))
    partial.replace(cached)
    return key
