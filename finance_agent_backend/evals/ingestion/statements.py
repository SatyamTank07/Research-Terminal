"""Step 17: is each primary statement stored as a table, and does the Auditor's table search find it?

Each statement found in the original HTML (`html_statements`) is matched against the stored table chunks by its
numbers, counted with repeats (a value the statement prints twice must be stored twice). The chunk holding the most of
them is the statement as stored; the item label it sits under does not matter (step 16 grades labels).

`<statement>_stored`:
  STORED      one table chunk holds at least MIN_STORED_SHARE of the numbers (PASS);
  SPLIT       no single chunk does, but a run of up to MAX_TABLES consecutive table chunks around it does: the statement
              was stored over several chunks, as printed over a page break (a page-footer table between the halves is
              a chunk of its own, so the run may hold one that adds nothing) (PASS);
  PARTIAL     fewer are stored, even in the best run: numbers were lost (FAIL);
  UNVERIFIED  no HTML table carries the statement's concepts, nothing to compare (neither pass nor fail).
`<statement>_findable` (the chunk `retrieve_10k_tables` returns for the statement, as the Auditor calls it):
  FOUND       it holds at least MIN_STORED_SHARE of the numbers, or it is the one chunk the statement is stored in
              (any loss is the stored check's FAIL) (PASS);
  ONE PIECE   it is one piece of a statement stored over several chunks: the Auditor reads part of it (FAIL);
  WRONG       it is another table (FAIL);
  NONE        the search returns nothing (FAIL);
  UNVERIFIED  as above.
"""

import math
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Mapping, Optional, Sequence

from app.agents.shared.filing.table_search import retrieve_10k_tables
from evals.ingestion.check import CheckResult
from evals.ingestion.html_statements import MAX_TABLES, STATEMENTS, HtmlStatement, numbers_in
from evals.ingestion.stored import StoredTable

MIN_STORED_SHARE = 0.95
CHECK_PREFIX = {"income_statement": "income", "balance_sheet": "balance", "cash_flow": "cash_flow"}


class StatementStatus(str, Enum):
    STORED = "STORED"
    SPLIT = "SPLIT"
    PARTIAL = "PARTIAL"
    FOUND = "FOUND"
    ONE_PIECE = "ONE PIECE"
    WRONG = "WRONG"
    NONE = "NONE"
    UNVERIFIED = "UNVERIFIED"


PASSING = {StatementStatus.STORED, StatementStatus.SPLIT, StatementStatus.FOUND}


def _pct(share: float) -> str:
    # Rounded down, so a share just under the bar (94.9%) never reads as the bar itself.
    return f"{math.floor(share * 100)}%"


def matched_share(numbers: Sequence[str], stored: Counter) -> float:
    """The share of the statement's numbers found in `stored`, repeats counted."""
    if not numbers:
        return 0.0
    return sum(min(count, stored[value]) for value, count in Counter(numbers).items()) / len(numbers)


@dataclass(frozen=True)
class StoredStatement:
    chunks: List[int]  # positions in the filing's table chunks, in filing order
    share: float


def locate(statement: HtmlStatement, chunk_numbers: Sequence[Counter]) -> Optional[StoredStatement]:
    """The chunk holding the most of the statement's numbers (the earlier one on a tie), widened, like the HTML side, to
    the smallest run of up to MAX_TABLES consecutive chunks around it that reaches the bar, else to the run holding the
    most (the smaller, then the earlier, on a tie); None when no table chunk is stored."""
    if not chunk_numbers:
        return None

    def share(run: range) -> float:
        return matched_share(statement.numbers, sum((chunk_numbers[i] for i in run), Counter()))

    shares = [matched_share(statement.numbers, numbers) for numbers in chunk_numbers]
    best = max(range(len(shares)), key=lambda i: (shares[i], -i))
    runs = [
        (share(run), -size, -start, run)
        for size in range(1, MAX_TABLES + 1)
        for start in range(best - size + 1, best + 1)
        if start >= 0 and (run := range(start, start + size)).stop <= len(chunk_numbers)
    ]
    reaching = [r for r in runs if r[0] >= MIN_STORED_SHARE]
    if reaching:
        smallest = max(r[1] for r in reaching)
        top = max(r for r in reaching if r[1] == smallest)
    else:
        top = max(runs)
    return StoredStatement(list(top[3]), top[0])


def grade_stored(prefix: str, statement: HtmlStatement, stored: Optional[StoredStatement], tables: Sequence[StoredTable]) -> CheckResult:
    check = f"{prefix}_stored"
    where = "" if stored is None else ", ".join(sorted({tables[i].item or "no label" for i in stored.chunks}))
    if stored is None or stored.share < MIN_STORED_SHARE:
        share = 0.0 if stored is None else stored.share
        detail = f"{StatementStatus.PARTIAL.value}: {_pct(share)} of its {len(statement.numbers)} numbers stored" + (f" ({where})" if where else "")
        return CheckResult(check, False, detail, f"{_pct(share)} PART")
    if len(stored.chunks) == 1:
        return CheckResult(check, True, f"{StatementStatus.STORED.value}: {_pct(stored.share)} in one chunk ({where})", _pct(stored.share))
    detail = f"{StatementStatus.SPLIT.value}: {_pct(stored.share)} over {len(stored.chunks)} neighbouring chunks ({where})"
    return CheckResult(check, True, detail, f"SPLIT {_pct(stored.share)}")


def grade_findable(
    prefix: str,
    statement: HtmlStatement,
    stored: Optional[StoredStatement],
    tables: Sequence[StoredTable],
    chunk_numbers: Sequence[Counter],
    picked_chunk_id: Optional[str],
) -> CheckResult:
    def result(status: StatementStatus, detail: str, cell: str) -> CheckResult:
        return CheckResult(f"{prefix}_findable", status in PASSING, f"{status.value}: {detail}", cell)

    if picked_chunk_id is None:
        return result(StatementStatus.NONE, "the table search returns nothing", "NONE")
    picked = next((i for i, table in enumerate(tables) if table.chunk_id == picked_chunk_id), None)
    share = 0.0 if picked is None else matched_share(statement.numbers, chunk_numbers[picked])
    label = "an unknown chunk" if picked is None else f"a chunk under {tables[picked].item or 'no label'}"
    in_run = stored is not None and picked in stored.chunks
    if share >= MIN_STORED_SHARE or (in_run and len(stored.chunks) == 1):
        return result(StatementStatus.FOUND, f"the search returns the statement ({_pct(share)}, {label})", "FOUND")
    if in_run:
        detail = f"the search returns 1 of the {len(stored.chunks)} chunks it is stored in ({_pct(share)} of its numbers)"
        return result(StatementStatus.ONE_PIECE, detail, f"1 PIECE {_pct(share)}")
    return result(StatementStatus.WRONG, f"the search returns another table, {label} ({_pct(share)} of its numbers)", f"WRONG {_pct(share)}")


def check_statements(
    html: Mapping[str, HtmlStatement], tables: Sequence[StoredTable], picked: Mapping[str, Optional[str]]
) -> List[CheckResult]:
    """Two checks per statement (stored, then findable), in STATEMENTS order; `picked` maps each statement to the chunk
    id the table search returned for it (None when nothing)."""
    chunk_numbers = [Counter(numbers_in(table.content)) for table in tables]
    results: List[CheckResult] = []
    for name in STATEMENTS:
        prefix = CHECK_PREFIX[name]
        statement = html.get(name)
        if statement is None:
            detail = f"{StatementStatus.UNVERIFIED.value}: no HTML table carries the {name.replace('_', ' ')}'s XBRL concepts"
            results += [CheckResult(f"{prefix}_{kind}", None, detail, "UNVERIFIED") for kind in ("stored", "findable")]
            continue
        stored = locate(statement, chunk_numbers)
        results.append(grade_stored(prefix, statement, stored, tables))
        results.append(grade_findable(prefix, statement, stored, tables, chunk_numbers, picked.get(name)))
    return results


def picked_chunks(ticker: str, fiscal_year: int) -> Dict[str, Optional[str]]:
    """The chunk the Auditor's table search returns for each statement (its call in `fetch_statement_tables`)."""
    picked: Dict[str, Optional[str]] = {}
    for name in STATEMENTS:
        found = retrieve_10k_tables(ticker, fiscal_year, statement_type=name, limit=1)
        picked[name] = found[0].chunk_id if found else None
    return picked
