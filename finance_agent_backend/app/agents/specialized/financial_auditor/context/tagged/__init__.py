"""Tagged extraction: the Auditor's fields read from the filing's own iXBRL facts (tags, position, maths, backup).

The Auditor's first choice; the names extractor (`context/extract.py`) reads a filing without iXBRL facts.
`extract_tagged` gives the same `ExtractionResult`, each field a value or a visible gap with its reason in
`field_provenance`. `layers=4` is tags, position, maths and backup; `layers=6` adds the confidence call and the
decision on flagged picks (`review.py`).
"""

from pathlib import Path
from typing import Dict, List, Optional, Set

from app.agents.specialized.financial_auditor.context.extract import ExtractionResult
from app.agents.specialized.financial_auditor.context.tagged.adapter import (
    finish,
    place,
    place_unprinted,
    printed_years,
    year_of_period,
)
from app.agents.specialized.financial_auditor.context.tagged.audit_checks import audit_checks
from app.agents.specialized.financial_auditor.context.tagged.backup import backup_candidates
from app.agents.specialized.financial_auditor.context.tagged.resolve import resolve_filing
from app.agents.specialized.financial_auditor.context.tagged.review import review_filing
from app.services.statement_tree import STATEMENT_KINDS, load_tree

# Older filings read for the years the newest does not print (the third balance-sheet year, a longer window).
OLDER_FILINGS = 2
LAYERS = (4, 6)


def extract_tagged(ticker: str, fiscal_year: int, target_years: Optional[List[int]] = None, *, layers: int = 4,
                   client=None, llm=None, cache_dir: Optional[Path] = None) -> ExtractionResult:
    """The filing's fields for the audit window (default: the three years ending at `fiscal_year`). The newest filing
    gives every year its statements print; up to two older filings fill the years it does not and the newest's gaps,
    and their values for years it does print become restatement candidates (`cross_filing_differences`). A value
    tagged only outside a filing's statements (another statement's opening balance) is used last. At `layers=6` each
    filing's picks are reviewed before they are placed (`client` / `llm` / `cache_dir` override the model calls)."""
    if layers not in LAYERS:
        raise ValueError(f"layers must be one of {LAYERS}, not {layers!r}")
    overrides = {name: value for name, value in (("client", client), ("llm", llm)) if value is not None}
    target_years = sorted(target_years or [fiscal_year - 2, fiscal_year - 1, fiscal_year])
    wanted = set(target_years) | {fiscal_year - 1}
    result = ExtractionResult(fiscal_year=fiscal_year, extractor="tagged")
    printed: Dict[str, Set[int]] = {}
    trees, filings, unprinted = [], [], []
    for filing_year in range(fiscal_year, fiscal_year - OLDER_FILINGS - 1, -1):
        if trees and all(wanted <= printed.get(kind, set()) for kind in STATEMENT_KINDS):
            break
        tree = load_tree(ticker, filing_year)
        if tree is None:
            continue
        periods = [period for period, year in year_of_period(tree, filing_year).items() if year in wanted]
        results = resolve_filing(tree, periods, backup_candidates)
        if layers == 6:
            results = review_filing(tree, results, cache_dir=cache_dir, **overrides)
        unprinted += place(result, results, tree, filing_year, printed)
        for kind, years in printed_years(tree, filing_year).items():
            printed.setdefault(kind, set()).update(years)
        trees.append(tree)
        filings.append((tree, results, filing_year))
    place_unprinted(result, unprinted)
    finish(result, target_years, trees)
    result.identity_checks = audit_checks(result, filings, target_years)
    return result


__all__ = ["extract_tagged"]
