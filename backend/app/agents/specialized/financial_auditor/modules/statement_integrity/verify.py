"""Screens the auditor's proposed input corrections: a correction must print its value in a table the judge was
shown, and only known fields on an existing record are applied."""

import copy
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from app.agents.shared.figures import collect_known_figures
from app.agents.specialized.financial_auditor.context.audit_inputs import (
    BOUGHT_FIELDS,
    AnnualFinancialInput,
    BalanceSheetInput,
    PriorBalanceSheetInput,
)
from app.agents.specialized.financial_auditor.modules.statement_integrity.schema import InputCorrection
from app.agents.specialized.financial_auditor.modules.statement_integrity.thresholds import (
    CITED_FIGURE_TOLERANCE_ABS,
    CITED_FIGURE_TOLERANCE_RATIO,
)

_CORRECTION_MODELS = {
    "annual": AnnualFinancialInput,
    "balance_sheet": BalanceSheetInput,
    "prior_balance_sheet": PriorBalanceSheetInput,
}
# Inputs are in $ millions; a table in thousands prints the same value x 1,000.
_TABLE_SCALES = (1.0, 1000.0)
# Omitted from the inputs these mean "none reported", which a correction may replace; an explicit None is a gap.
_ZERO_WHEN_OMITTED = ("marketable_securities", "short_term_debt", "long_term_debt")
# Set when a line was not read whole: a correction may not stand in for it.
_UNREAD_MARKS = {"marketable_securities": "uncounted_securities", "noncontrolling_interests": "unread_noncontrolling_interests"}
# Lines that hold the owners' share only; the statements print a total with the minority share right beside them.
_OWNERS_SHARE = ("stockholders_equity", "net_income")
_MINORITY_ROW = re.compile(r"non-?\s?controlling|minority (?:interest|share|owner)", re.IGNORECASE)
_NOT_A_LINE = ("fiscal_year", *BOUGHT_FIELDS, *_UNREAD_MARKS.values())


def cites_figure(value: float, text: str) -> bool:
    """Whether `value` ($ millions) is printed in `text`, as shown or x 1,000 for a table in thousands.

    Zero always passes: tables print it as a dash."""
    if value == 0:
        return True
    known = collect_known_figures(text)
    for scale in _TABLE_SCALES:
        target = abs(value) * scale
        tolerance = max(CITED_FIGURE_TOLERANCE_ABS, CITED_FIGURE_TOLERANCE_RATIO * target)
        if any(abs(k - target) <= tolerance for k in known):
            return True
    return False


def citation_rejection(value: float, source_chunk_id: Optional[str], pool: Mapping[str, str]) -> Optional[str]:
    """Why a cited figure is not supported (no cite, a table the judge was not shown, value not printed), else None."""
    if not source_chunk_id:
        return "no source table cited"
    text = pool.get(source_chunk_id)
    if text is None:
        return f"cites chunk {source_chunk_id}, which was not among the tables shown"
    if not cites_figure(value, text):
        return f"{value:,.2f} is not printed in the cited table {source_chunk_id}"
    return None


def screen_cited_corrections(
    corrections: Optional[List[InputCorrection]],
    pool: Mapping[str, str],
) -> Tuple[List[InputCorrection], List[Dict[str, Any]]]:
    """Corrections whose value is printed in the table they cite; the rest are rejected with the reason."""
    accepted: List[InputCorrection] = []
    rejected: List[Dict[str, Any]] = []
    for corr in corrections or []:
        reason = citation_rejection(corr.value, corr.source_chunk_id, pool)
        if reason:
            rejected.append({**corr.model_dump(), "rejection": reason})
        else:
            accepted.append(corr)
    return accepted, rejected


def _adds_the_minority_share(value: float, previous: float, text: str) -> bool:
    """Whether `value` is the owners' figure `previous` plus the minority share that the same table prints."""
    if value <= previous:
        return False
    printed = [figure for line in text.splitlines() if _MINORITY_ROW.search(line)
               for figure in collect_known_figures(line) if figure]
    # three rounded figures: the total, the owners' share and the minority share
    return any(abs(figure - (value - previous) * scale) <= 1 for figure in printed for scale in _TABLE_SCALES)


def apply_input_corrections(
    base_inputs: Dict[str, Any],
    corrections: Optional[List[InputCorrection]],
    pool: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """
    Applies cited corrections to extracted audit inputs (deep-copied). A correction replaces a value; it never fills a
    line that is missing: the figure may be printed and still belong to another line. With the cited tables (`pool`)
    a total that includes the minority share does not replace the owners' share either.

    Returns {"inputs": corrected kwargs, "applied": [...], "rejected": [...]}.
    """
    inputs = copy.deepcopy(base_inputs)
    applied, rejected = [], []
    for corr in corrections or []:
        model = _CORRECTION_MODELS[corr.target]
        if corr.field not in model.model_fields or corr.field in _NOT_A_LINE:
            rejected.append({**corr.model_dump(), "rejection": f"unknown field '{corr.field}'"})
            continue
        if corr.target == "annual":
            record = next((r for r in inputs["annual_financials"] if r.get("fiscal_year") == corr.fiscal_year), None)
        else:
            record = inputs.get(corr.target)
            if record is not None and record.get("fiscal_year") != corr.fiscal_year:
                record = None
        if record is None:
            rejected.append({**corr.model_dump(), "rejection": f"no {corr.target} record for FY{corr.fiscal_year}"})
            continue
        if record.get(_UNREAD_MARKS.get(corr.field, "")):
            rejected.append({**corr.model_dump(), "rejection": "the line was not read whole; a correction cannot fill it"})
            continue
        previous = record.get(corr.field)
        none_reported = corr.field in _ZERO_WHEN_OMITTED and corr.field not in record
        if previous is None and not none_reported:
            rejected.append({**corr.model_dump(), "rejection": "the line is missing from the inputs; a correction cannot fill it"})
            continue
        if corr.field in _OWNERS_SHARE and _adds_the_minority_share(corr.value, previous, (pool or {}).get(corr.source_chunk_id, "")):
            rejected.append({**corr.model_dump(), "rejection": "the total includes the minority share; the line holds the owners' share only"})
            continue
        record[corr.field] = corr.value
        applied.append({**corr.model_dump(), "previous_value": previous})
    return {"inputs": inputs, "applied": applied, "rejected": rejected}
