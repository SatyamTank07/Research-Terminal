"""The kept model replies, read back from disk as the JSON objects the agents asked for."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from app.agents.shared.llm_call import parse_json_content
from evals.grounding.reports import CACHE_DIR

REPLIES = CACHE_DIR / "replies"


@dataclass(frozen=True)
class Reply:
    text: str
    answer: Mapping[str, Any]


def replies_naming(field: str, folder: Path = REPLIES) -> Iterator[Reply]:
    """Every kept reply that holds a JSON object with this field."""
    for path in sorted(folder.glob("*.json")):
        text = _content(path)
        answer = parse_json_content(text) if text and f'"{field}"' in text else {}
        if field in answer:
            yield Reply(text, answer)


def _content(path: Path) -> Optional[str]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None  # an embedding, or another kind of call
    return content if isinstance(content, str) else None
