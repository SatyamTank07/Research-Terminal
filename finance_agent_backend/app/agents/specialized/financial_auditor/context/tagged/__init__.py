"""Tagged extraction: the Auditor's fields read from the filing's own iXBRL facts (tags, position, maths, backup).

Built beside the names extractor (`context/extract.py`); the Auditor is not wired to it yet. `extract_tagged` gives the
same `ExtractionResult`, each field a value or a visible gap with its reason in `field_provenance`.
"""

from typing import Dict, List, Optional, Set

from app.agents.specialized.financial_auditor.context.extract import ExtractionResult
from app.agents.specialized.financial_auditor.context.tagged.adapter import (
    finish,
    place,
    place_unprinted,
    printed_years,
    year_of_period,
)
from app.agents.specialized.financial_auditor.context.tagged.backup import backup_candidates
from app.agents.specialized.financial_auditor.context.tagged.resolve import resolve_filing
from app.services.statement_tree import STATEMENT_KINDS, load_tree

# Older filings read for the years the newest does not print (the third balance-sheet year, a longer window).
OLDER_FILINGS = 2


def extract_tagged(ticker: str, fiscal_year: int, target_years: Optional[List[int]] = None) -> ExtractionResult:
    """The filing's fields for the audit window (default: the three years ending at `fiscal_year`). The newest filing
    gives every year its statements print; up to two older filings fill the years it does not and the newest's gaps,
    and their values for years it does print become restatement candidates (`cross_filing_differences`). A value
    tagged only outside a filing's statements (another statement's opening balance) is used last."""
    target_years = sorted(target_years or [fiscal_year - 2, fiscal_year - 1, fiscal_year])
    wanted = set(target_years) | {fiscal_year - 1}
    result = ExtractionResult(fiscal_year=fiscal_year)
    printed: Dict[str, Set[int]] = {}
    trees, unprinted = [], []
    for filing_year in range(fiscal_year, fiscal_year - OLDER_FILINGS - 1, -1):
        if trees and all(wanted <= printed.get(kind, set()) for kind in STATEMENT_KINDS):
            break
        tree = load_tree(ticker, filing_year)
        if tree is None:
            continue
        periods = [period for period, year in year_of_period(tree, filing_year).items() if year in wanted]
        unprinted += place(result, resolve_filing(tree, periods, backup_candidates), tree, filing_year, printed)
        for kind, years in printed_years(tree, filing_year).items():
            printed.setdefault(kind, set()).update(years)
        trees.append(tree)
    place_unprinted(result, unprinted)
    return finish(result, target_years, trees)


__all__ = ["extract_tagged"]
