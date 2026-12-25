"""A tagged extraction with an unread line: the line becomes a named gap and every other value is kept.

Runs only when neither extractor gives a complete audit; a complete extraction never changes here. An audit needs the
revenue of the target year and the year before (every margin divides by it, and one year shows no trend). Any other line
may be a gap: it is listed as missing with its reason, and what needs it is unknown.
"""

import dataclasses
import math
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Type

from pydantic import BaseModel, ValidationError

from app.agents.specialized.financial_auditor.context.audit_inputs import (
    AnnualFinancialInput,
    BalanceSheetInput,
    validate_audit_inputs,
)
from app.agents.specialized.financial_auditor.context.extract import (
    REQUIRED_ANNUAL_FIELDS,
    REQUIRED_BALANCE_FIELDS,
    SHARE_COUNT_FIELDS,
    ExtractionResult,
)

INVALID_VALUE = "gap: invalid value"
NOT_REPORTED = "not reported"
SHARE_COUNT = "share_count (weighted diluted or period-end)"
_EXCLUDED = "excluded from the audit window"
# The annual figures keep weighted diluted shares under another name than their provenance and the balance sheet do.
_SHARES_ANNUAL, _SHARES = "diluted_weighted_shares", "weighted_diluted_shares"


class InvalidValue(NamedTuple):
    year: int
    field: str
    value: float
    reason: str


def _why_invalid(model: Type[BaseModel], year: int, field: str, value: Any) -> Optional[str]:
    """Why the audit's input model refuses this one value, or None when it accepts it."""
    if field not in model.model_fields:
        return None
    if not math.isfinite(value):
        return "not a finite number"
    base = {"fiscal_year": year, "revenue": 0.0} if model is AnnualFinancialInput else {"fiscal_year": year}
    try:
        model.model_validate({**base, field: value})
    except ValidationError as e:
        return e.errors()[0]["msg"].removeprefix("Value error, ").split(". ")[0]
    return None


def inputs_are_valid(extraction: ExtractionResult) -> bool:
    """Whether the audit's input models accept what the extraction hands them."""
    try:
        validate_audit_inputs(extraction.to_tool_kwargs())
    except ValidationError:
        return False
    return True


def _invalid_values(extraction: ExtractionResult) -> List[InvalidValue]:
    """Every extracted value the audit's input models refuse (a negative capex, a share count out of scale)."""
    found: Dict[Tuple[int, str], InvalidValue] = {}
    for model, years in ((AnnualFinancialInput, extraction.annual), (BalanceSheetInput, extraction.balance)):
        for year, values in years.items():
            for name, value in values.items():
                reason = _why_invalid(model, year, name, value)
                if reason:
                    field = _SHARES if name == _SHARES_ANNUAL else name
                    found.setdefault((year, field), InvalidValue(year, field, value, reason))
    return list(found.values())


def drop_invalid_values(extraction: ExtractionResult) -> None:
    """Turns each value the input models refuse into a gap with its reason, in place. The audit window ends after a
    year that loses a required line."""
    for bad in _invalid_values(extraction):
        for name in (_SHARES, _SHARES_ANNUAL) if bad.field == _SHARES else (bad.field,):
            extraction.annual.get(bad.year, {}).pop(name, None)
            extraction.balance.get(bad.year, {}).pop(name, None)
        entry = extraction.field_provenance.setdefault(f"FY{bad.year}.{bad.field}", {})
        entry.update(status=INVALID_VALUE, reason=bad.reason)
        extraction.warnings.append(f"FY{bad.year}: {_words(bad.field)} of {bad.value:,.2f} was not used ({bad.reason}).")
        if bad.field in REQUIRED_ANNUAL_FIELDS:
            extraction.years = [y for y in extraction.years if y > bad.year]


def keep_with_gaps(extraction: ExtractionResult, target_years: List[int]) -> Optional[ExtractionResult]:
    """The extraction as an audit input whose unread lines are named gaps, or None without two years of revenue.

    The window holds the target year and the year before. An older year is added while it has every required line the
    target year has, so no trend rests on a year that is worse than the one it is compared with."""
    year = extraction.fiscal_year

    def missing(y: int, fields: List[str]) -> List[str]:
        return [f for f in fields if extraction.annual.get(y, {}).get(f) is None]

    if missing(year, ["revenue"]) or missing(year - 1, ["revenue"]):
        return None
    years = [year - 1, year]
    warnings = [w for w in extraction.warnings if _EXCLUDED not in w]
    read_lines = [f for f in REQUIRED_ANNUAL_FIELDS if f not in missing(year, REQUIRED_ANNUAL_FIELDS)]
    for older in sorted((y for y in target_years if y < year - 1), reverse=True):
        lacks = missing(older, read_lines)
        if older != years[0] - 1 or lacks:
            if lacks:
                warnings.append(f"FY{older} {_EXCLUDED} (missing: {', '.join(lacks)}).")
            break
        years.insert(0, older)

    kept = dataclasses.replace(extraction, years=years, warnings=warnings, missing_fields=list(extraction.missing_fields),
                               has_gaps=True)
    for y in years:
        for name in missing(y, REQUIRED_ANNUAL_FIELDS):
            _name_gap(kept, f"FY{y}.{name}", y, name)
    latest_balance = kept.balance.get(year, {})
    for name in REQUIRED_BALANCE_FIELDS:
        if latest_balance.get(name) is None:
            _name_gap(kept, f"FY{year}.balance_sheet.{name}", year, name)
    if all(latest_balance.get(name) is None for name in SHARE_COUNT_FIELDS):
        _name_gap(kept, f"FY{year}.{SHARE_COUNT}", year, "share_count")
    return kept


def _name_gap(extraction: ExtractionResult, entry: str, year: int, field: str) -> None:
    if entry not in extraction.missing_fields:
        extraction.missing_fields.append(entry)
    status = gap_status(extraction.field_provenance, year, field)
    if status != NOT_REPORTED:
        extraction.warnings.append(f"FY{year}: {_words(field)} could not be read or confirmed ({status}); what needs it "
                                   "is unknown, not counted as $0.")


def gap_status(provenance: Dict[str, Dict[str, Any]], year: int, field: str) -> str:
    """Why the line is not there, in the extraction's words ("not found" when it left no record)."""
    name = _SHARES if field == "share_count" else field
    return str(provenance.get(f"FY{year}.{name}", {}).get("status") or "not found").removeprefix("gap: ")


def _words(field: str) -> str:
    return field.replace("_", " ")
