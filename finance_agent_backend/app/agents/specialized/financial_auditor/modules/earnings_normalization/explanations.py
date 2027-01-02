"""What the filing says about one row: which brand was written down, which lawsuit was settled. A row names only a kind of
cost; the event behind it stands in the notes right under the table, or in a paragraph that gives the same amount.

A row points to its notes by a mark: "(3)" or "(a)" at the end of its label, or "2,3" in the cell after an amount. The
notes open the text after the table and may run over several chunks. A paragraph has no mark: a sentence counts only when
it prints the row's amount and names the same kind of event.
"""

import re
from typing import Dict, Iterable, List, Pattern, Sequence, Tuple

from app.services.statement_tree import FilingTree

MAX_NOTE_CHARS = 700
MAX_SENTENCE_CHARS = 400
_CHUNKS_AFTER_TABLE = 6
_SENTENCE_END = re.compile(r"(?<=[.;])\s+(?=[A-Z(])|\n\s*\n")
_BRACKETED = re.compile(r"^\(([a-z]|\d{1,2})\)\s+(\S.*)$")
_BARE = re.compile(r"^(\d{1,2})\s+([A-Z].*)$")
_LABEL_MARKS = re.compile(r"(?:\((?:[a-z]|\d{1,2})\)[\s,]*)+$")
_CELL_MARKS = re.compile(r"^\d{1,2}(?:\s*,\s*\d{1,2})*$")
_PAGE_FURNITURE = re.compile(r"^(?:\d{1,3}|table of contents|[^.$]{0,70})$", re.I)


def notes_of_row(tree: FilingTree, chunk_id: str, label: str) -> Tuple[str, ...]:
    """The notes of the row with this label, cut to the sentences that give an amount or a year."""
    marks: List[str] = []
    bare: List[str] = []
    for line in tree.texts.get(chunk_id, "").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.strip().startswith("|") and _plain(cells[0]) == _plain(label) and _plain(label):
            found = _LABEL_MARKS.search(cells[0])
            marks += re.findall(r"\(([a-z]|\d{1,2})\)", found.group(0)) if found else []
            bare += [mark.strip() for before, cell in zip(cells[1:], cells[2:])
                     if _CELL_MARKS.match(cell) and re.search(r"\d", before) for mark in cell.split(",")]
    if not (marks or bare):
        return ()
    notes, numbered_bare = _notes_under(tree, chunk_id)
    wanted = marks + (bare if numbered_bare and set(bare) <= notes.keys() else [])  # else the cell is an amount
    return tuple(text for mark in dict.fromkeys(wanted) if mark in notes and (text := _telling(notes[mark])))


def sentences_on(tree: FilingTree, amounts: Iterable[float], kinds: Sequence[Pattern[str]]) -> Tuple[str, ...]:
    """Per amount ($ millions) the sentence that gives it and names one of `kinds`; the one with the most figures, which
    says most about what is inside."""
    found: List[str] = []
    for amount in amounts:
        printed = re.compile(r"\$\s?" + _figure(amount) + r"\s+million")
        telling = [one for one in _sentences(tree) if printed.search(one) and any(kind.search(one.lower()) for kind in kinds)]
        if telling:
            found.append(max(telling, key=lambda one: (one.count("$"), -len(one))))
    return tuple(_cut(one, MAX_SENTENCE_CHARS) for one in dict.fromkeys(found))


def _figure(amount: float) -> str:
    """The amount as prose prints it: whole millions, or one decimal where the filing gives thousands."""
    exact = f"{amount:,.1f}"
    whole = re.escape(exact[:-2]) + r"(?:\.0)?"
    return whole if exact.endswith(".0") else re.escape(exact)


def _sentences(tree: FilingTree) -> List[str]:
    return [re.sub(r"\s+", " ", one).replace("$ ", "$").strip() for text in tree.prose if "$" in text
            for one in _SENTENCE_END.split(text)]


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def _plain(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _LABEL_MARKS.sub("", label.strip().lower())).strip()


def _notes_under(tree: FilingTree, chunk_id: str) -> Tuple[Dict[str, str], bool]:
    """Mark -> note, in the order 1, 2, 3 or a, b, c, and whether the marks are printed without brackets. Reading stops
    at the first line that belongs to no note."""
    order = list(tree.texts)
    at = order.index(chunk_id)
    notes: Dict[str, str] = {}
    pattern = None
    for following in order[at + 1:at + 1 + _CHUNKS_AFTER_TABLE]:
        for line in map(str.strip, tree.texts[following].splitlines()):
            if not line:
                continue
            pattern = pattern or next((one for one in (_BRACKETED, _BARE) if one.match(line)), None)
            match = pattern.match(line) if pattern else None
            if match and match.group(1) == _next_mark(notes, match.group(1)):
                notes[match.group(1)] = match.group(2)
            elif not (notes and _PAGE_FURNITURE.match(line)):
                return notes, pattern is _BARE
    return notes, pattern is _BARE


def _next_mark(notes: Dict[str, str], first: str) -> str:
    if not notes:
        return "a" if first.isalpha() else "1"
    last = list(notes)[-1]
    return chr(ord(last) + 1) if last.isalpha() else str(int(last) + 1)


def _telling(note: str) -> str:
    sentences: Sequence[str] = re.split(r"(?<=[.;])\s+(?=[A-Z(])", re.sub(r"\$\s+", "$", note))
    kept = " ".join(one for one in sentences if re.search(r"\$\d|\b20\d\d\b", one))
    return _cut(kept, MAX_NOTE_CHARS)
