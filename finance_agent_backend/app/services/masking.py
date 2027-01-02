"""Hides keys and passwords in text that is logged or stored."""

import re

_SECRETS = re.compile(
    r"\b(?:vck|sk|pk)[-_][A-Za-z0-9_-]{6,}"  # AI gateway and Langfuse keys
    r"|(?<=Bearer )[^\s'\"]+"
    r"|(?<=://)[^\s/@]+:[^\s/@]+(?=@)"  # user:password of a database address
)


def mask_secrets(text: str) -> str:
    return _SECRETS.sub("***", text)
