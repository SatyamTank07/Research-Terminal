"""llm_fallback: the model copies the audit inputs from the fetched statement tables, and code checks every copied figure.

The model copies figures as printed; code reads each table's unit. A figure is used only when it is printed for that
year in the statement it belongs to; a balance sheet only when its total assets are printed twice (total assets = total
liabilities and equity), so a side table cannot stand in for it. A figure that fails costs only its own line, which
becomes a named gap (`gaps.py`). Where the parsed statements hold the line, their value is kept over the copied one.
"""

import copy
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple, Type, Union

from pydantic import AliasChoices, BaseModel

from app.agents.shared.prompts import render_prompt
from app.agents.specialized.financial_auditor.context.audit_inputs import (
    AnnualFinancialInput,
    BalanceSheetInput,
)
from app.agents.specialized.financial_auditor.context.extract import (
    DEBT_FIELDS,
    INCOME_STATEMENT_SYNONYMS,
    ExtractionResult,
    copied_shares,
    percent_difference,
    states_millions,
)
from app.agents.specialized.financial_auditor.context.gaps import drop_invalid_values, keep_with_gaps
from app.services.financial_tables import StatementGrid, StatementRow, parse_statement_table, parse_value_token

DISAGREEMENT_PCT = 1.0

INCOME, CASH_FLOW, BALANCE = "income_statement", "cash_flow", "balance_sheet"
STATEMENT_FIELDS = {
    INCOME: ("revenue", "cost_of_revenue", "gross_profit", "operating_expenses", "operating_income", "interest_income",
             "interest_expense", "pretax_income", "income_tax_expense", "net_income", "net_income_total",
             "diluted_weighted_shares"),
    CASH_FLOW: ("operating_cash_flow", "capital_expenditures", "depreciation_amortization", "stock_based_compensation",
                "deferred_income_taxes"),
    BALANCE: ("cash_and_equivalents", "marketable_securities", "short_term_debt", "long_term_debt", "stockholders_equity",
              "noncontrolling_interests", "period_end_shares_outstanding", "current_assets", "current_liabilities",
              "total_assets", "accounts_receivable", "inventories", "accounts_payable"),
}
_STATEMENT_OF = {name: statement for statement, names in STATEMENT_FIELDS.items() for name in names}
_SHARES = ("diluted_weighted_shares", "period_end_shares_outstanding")
# Outflows and costs: used as a magnitude whatever sign the statement prints them with.
_MAGNITUDES = ("cost_of_revenue", "operating_expenses", "interest_expense", "capital_expenditures",
               "depreciation_amortization")
# A loss or a deficit is a finding of its own, so the copied sign must be the printed one.
_SIGNED = ("revenue", "gross_profit", "operating_income", "pretax_income", "net_income", "net_income_total",
           "operating_cash_flow", "stockholders_equity")
# A filer without an operating line prints a line beside it that is easily taken for one.
_NOT_OPERATING_INCOME = re.compile("|".join(
    INCOME_STATEMENT_SYNONYMS["pretax_income"] + INCOME_STATEMENT_SYNONYMS["net_income_total"]))
UNBALANCED = "no balance sheet whose total assets equal total liabilities and equity"


def render_transcription_prompt(
    *,
    ticker: str,
    audit_years: List[int],
    tables: Dict[str, List[Dict[str, Any]]],
    extraction_diagnostics: Optional[Dict[str, Any]],
) -> str:
    """The transcription prompt: every fetched statement table (target and prior filings) with its chunk id."""
    return render_prompt(
        "financial_auditor", "context/transcribe.j2",
        ticker=ticker,
        audit_years=audit_years,
        tables={st: items for st, items in tables.items() if items},
        extraction_json=json.dumps(extraction_diagnostics, default=str) if extraction_diagnostics else None,
    )


class NotConfirmed(ValueError):
    """Why a copied figure is not used."""


class _Confirmed(NamedTuple):
    value: float  # $ millions, or millions of shares
    provenance: Dict[str, Any]


@dataclass(frozen=True)
class _Table:
    """One fetched statement table with the unit its figures are printed in."""

    statement: str
    grid: StatementGrid
    divisor: float

    def find(self, figure: float, year: int, *, in_captions: bool = False) -> List[Tuple[StatementRow, float]]:
        """The rows printing `figure` for `year`, with the printed value; any column when the table names no year."""
        return [(row, value) for row in self.grid.value_rows for value in self._printed(row, year, in_captions)
                if math.isclose(abs(value), abs(figure), rel_tol=1e-6, abs_tol=0.005)]

    def _printed(self, row: StatementRow, year: int, in_captions: bool) -> Iterator[float]:
        if self.grid.periods:
            if row.values.get(year) is not None:
                yield row.values[year]
        else:
            yield from row.tokens
        if in_captions:  # "Common stock, 281,000,000 shares outstanding"
            yield from (v for v in map(parse_value_token, row.label.replace(";", " ").split()) if isinstance(v, float))


def _read_tables(tables: Dict[str, List[Dict[str, Any]]]) -> List[_Table]:
    """Every fetched statement table, the newest filing's first. A table that states no unit has the unit the filing's
    other statements state, when they agree."""
    grids = [(statement, parse_statement_table(p.get("table_markdown") or "", chunk_id=p.get("chunk_id"),
                                               filing_year=p.get("fiscal_year")))
             for statement in STATEMENT_FIELDS for p in tables.get(statement) or []]
    stated: Dict[Optional[int], Set[float]] = {}
    for _, grid in grids:
        if grid.scale_divisor != 1.0 or states_millions(grid):
            stated.setdefault(grid.filing_year, set()).add(grid.scale_divisor)

    def divisor(grid: StatementGrid) -> float:
        units = stated.get(grid.filing_year, set())
        return next(iter(units)) if grid.scale_divisor == 1.0 and not states_millions(grid) and len(units) == 1 \
            else grid.scale_divisor

    read = [_Table(statement, grid, divisor(grid)) for statement, grid in grids]
    return sorted(read, key=lambda t: -(t.grid.filing_year or 0))


def _confirm(field: str, copied: Union[float, List[float]], year: int, tables: List[_Table]) -> _Confirmed:
    """The copied figure (or the sum of the lines copied for it) in the audit's units; raises `NotConfirmed`."""
    parts = copied if isinstance(copied, list) else [copied]
    statement = _STATEMENT_OF[field].replace("_", " ")
    if not any(parts):
        raise NotConfirmed("the model wrote 0; a line that is not printed is not known to be zero")
    total, found = 0.0, []
    for part in parts:
        if not part:
            continue
        match = next(((t, row, value) for t in tables
                      for row, value in t.find(part, year, in_captions=field == "period_end_shares_outstanding")), None)
        if match is None:
            raise NotConfirmed(f"{part:,.2f} is not printed for FY{year} in the {statement}")
        table, row, value = match
        if field == "operating_income" and _NOT_OPERATING_INCOME.search(row.norm_label):
            raise NotConfirmed(f"{part:,.2f} is printed as \"{row.label}\"")
        if field in _SIGNED and (value < 0) != (part < 0):
            raise NotConfirmed(f"{part:,.2f} is printed with the other sign in the {statement}")
        if field in _SHARES:
            shares = copied_shares(table.grid, abs(part), f"{row.section or ''} {row.norm_label}")
            if not shares:
                raise NotConfirmed(f"{part:,.2f} is not a share count in any unit")
            total += shares
        else:
            total += (abs(part) if field in _MAGNITUDES else part) / table.divisor
        found.append((table, row))
    first = found[0][0].grid
    return _Confirmed(round(total, 4), {
        "statement": _STATEMENT_OF[field], "labels": [row.label for _, row in found], "chunk_id": first.chunk_id,
        "filing_year": first.filing_year, "status": "copied by the model, printed in the statement",
    })


def _balanced_tables(total_assets: Any, year: int, tables: List[_Table]) -> List[_Table]:
    """The newest filing's balance sheet tables that print `total_assets` for `year` on two lines, or none."""
    if not isinstance(total_assets, float) or not total_assets:
        return []
    for filing in dict.fromkeys(t.grid.filing_year for t in tables):
        own = [t for t in tables if t.grid.filing_year == filing]
        if sum(len(t.find(total_assets, year)) for t in own) >= 2:
            return own
    return []


# ----------------------------------------------------------------------
# The model's reply
# ----------------------------------------------------------------------
def _names_of(model: Type[BaseModel]) -> Dict[str, str]:
    """Every name the input model accepts for a field -> the field."""
    names = {}
    for field, info in model.model_fields.items():
        choices = info.validation_alias.choices if isinstance(info.validation_alias, AliasChoices) else []
        names.update({str(alias): field for alias in (field, *choices)})
    return names


def _number(raw: Any) -> Union[None, float, List[float]]:
    if isinstance(raw, list):
        parts = [_number(part) for part in raw]
        return parts if parts and all(isinstance(part, float) for part in parts) else None
    value = parse_value_token(raw) if isinstance(raw, str) else raw
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _copied_lines(raw: Dict[str, Any], years: List[int]) -> Dict[int, Dict[str, Union[float, List[float]]]]:
    """{year: {field: figure as printed}} of the reply; anything that is not a figure of a known line is left out."""
    copied: Dict[int, Dict[str, Union[float, List[float]]]] = {}
    annual = raw.get("annual_financials")
    records = [(BalanceSheetInput, raw.get("balance_sheet")), (BalanceSheetInput, raw.get("prior_balance_sheet"))]
    records += [(AnnualFinancialInput, r) for r in (annual if isinstance(annual, list) else [])]
    for model, record in records:
        if not isinstance(record, dict):
            continue
        names = _names_of(model)
        values = {names[k]: _number(v) for k, v in record.items() if k in names}
        year = values.pop("fiscal_year", None)
        if not isinstance(year, float) or int(year) not in years:
            continue
        for field, value in values.items():
            field = "diluted_weighted_shares" if field == "weighted_diluted_shares" else field
            if value is not None:
                copied.setdefault(int(year), {}).setdefault(field, value)
    return copied


# ----------------------------------------------------------------------
# The checked copy as audit inputs
# ----------------------------------------------------------------------
def _start_from(parsed: Optional[ExtractionResult], fiscal_year: int, log: List[str], *, balance_failed: bool) -> ExtractionResult:
    """The parsed statements the copy completes, without a balance sheet that did not balance."""
    result = copy.deepcopy(parsed) if parsed is not None else ExtractionResult(fiscal_year=fiscal_year)
    result.extractor, result.missing_fields = "model", []
    if balance_failed and result.balance.pop(fiscal_year, None):
        log.append(f"FY{fiscal_year}: the parsed balance sheet does not balance and was not used.")
    return result


def _store(result: ExtractionResult, year: int, field: str, value: float) -> None:
    if _STATEMENT_OF[field] == BALANCE:
        result.balance.setdefault(year, {})[field] = value
        return
    result.annual.setdefault(year, {})[field] = value
    if field == "diluted_weighted_shares":
        result.balance.setdefault(year, {})["weighted_diluted_shares"] = value


def check_copied_statements(
    raw: Dict[str, Any],
    tables: Dict[str, List[Dict[str, Any]]],
    parsed: Optional[ExtractionResult],
    fiscal_year: int,
    target_years: List[int],
    log: List[str],
    *,
    parsed_balance_failed: bool = False,
) -> Optional[ExtractionResult]:
    """The model's copy as audit inputs: each figure confirmed in the printed tables, each other line a named gap, or
    None without confirmed revenue for the target year and the year before."""
    result = _start_from(parsed, fiscal_year, log, balance_failed=parsed_balance_failed)
    read = _read_tables(tables)
    copied = _copied_lines(raw, target_years)
    for year in sorted({*copied, fiscal_year, fiscal_year - 1}):
        lines = copied.get(year, {})
        balance = _balanced_tables(lines.get("total_assets"), year, [t for t in read if t.statement == BALANCE])
        for field in dict.fromkeys([*lines, *DEBT_FIELDS]):  # an unconfirmed balance sheet leaves its debt unknown too
            statement = _STATEMENT_OF[field]
            key = f"FY{year}.{'weighted_diluted_shares' if field == 'diluted_weighted_shares' else field}"
            values = result.balance if statement == BALANCE else result.annual
            known = values.get(year, {}).get(field)
            try:
                if statement == BALANCE and not balance:
                    raise NotConfirmed(UNBALANCED)
                if field not in lines:
                    continue  # a balance sheet without the line: none reported
                own = balance if statement == BALANCE else [t for t in read if t.statement == statement]
                confirmed = _confirm(field, lines[field], year, own)
            except NotConfirmed as why:
                if known is None:
                    result.field_provenance[key] = {"status": f"gap: {why}"}
                    if field in lines:
                        log.append(f"{key} copied by the model was not used: {why}.")
                continue
            if known is None:
                _store(result, year, field, confirmed.value)
                result.field_provenance[key] = confirmed.provenance
            elif percent_difference(known, confirmed.value) > DISAGREEMENT_PCT:
                log.append(f"Disagreement on {key}: parsed {known:,.2f} kept over the model's copy {confirmed.value:,.2f}.")
    drop_invalid_values(result)
    return keep_with_gaps(result, target_years)
