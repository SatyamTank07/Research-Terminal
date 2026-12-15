"""Tagged extraction: the Auditor's fields read from the filing's own iXBRL facts (tags, position, maths, backup).

Built beside the names extractor (`context/extract.py`); the Auditor is not wired to it yet. `extract_tagged` gives the
same `ExtractionResult`, each field a value or a visible gap with its reason in `field_provenance`.
"""

from typing import List, Optional

from app.agents.specialized.financial_auditor.context.extract import ExtractionResult
from app.agents.specialized.financial_auditor.context.tagged.adapter import finish, place
from app.agents.specialized.financial_auditor.context.tagged.backup import backup_candidates
from app.agents.specialized.financial_auditor.context.tagged.resolve import resolve_filing
from app.services.statement_tree import load_tree


def extract_tagged(ticker: str, fiscal_year: int, target_years: Optional[List[int]] = None) -> ExtractionResult:
    """The filing's fields for the audit window (default: the three years ending at `fiscal_year`)."""
    target_years = sorted(target_years or [fiscal_year - 2, fiscal_year - 1, fiscal_year])
    result = ExtractionResult(fiscal_year=fiscal_year)
    tree = load_tree(ticker, fiscal_year)
    trees = []
    if tree is not None:
        trees.append(tree)
        place(result, resolve_filing(tree, tree.periods, backup_candidates), tree, fiscal_year)
    return finish(result, target_years, trees)


__all__ = ["extract_tagged"]
