"""Resolved fields -> the `ExtractionResult` the Auditor reads from the names extractor, so the switch after part E is a
swap: the same years, keys (in millions), audit window, missing fields and warnings. Each field's provenance also
carries its status, source, reason and tagged concepts."""

from typing import Dict, List, Tuple

from app.agents.specialized.financial_auditor.context.extract import (
    REQUIRED_ANNUAL_FIELDS,
    REQUIRED_BALANCE_FIELDS,
    SHARE_COUNT_FIELDS,
    ExtractionResult,
)
from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from app.agents.specialized.financial_auditor.context.tagged.resolve import FieldResult
from app.services.financial_tables import parse_statement_table, render_clean_statement
from app.services.statement_tree import STATEMENT_KINDS, FilingTree

MILLION = 1e6
# The Auditor keeps weighted diluted shares under two names: with the annual figures and with the balance sheet.
ANNUAL_ALIASES = {"weighted_diluted_shares": "diluted_weighted_shares"}
LATEST_YEAR_CHECKS = ["gross_profit", "pretax_income", "income_tax_expense", "depreciation_amortization",
                      "stock_based_compensation"]


def year_of_period(tree: FilingTree, fiscal_year: int) -> Dict[str, int]:
    """Each annual period end of the filing -> its fiscal year (the newest is the filing's own)."""
    return {period: fiscal_year - i for i, period in enumerate(tree.periods)}


def _provenance(result: FieldResult, statement: str, fiscal_year: int, tree: FilingTree) -> dict:
    chosen = result.chosen
    facts = chosen.facts if chosen else ()
    chunk_ids = [f.chunk_id for f in facts if f.chunk_id]
    statement_chunks = tree.statement_tables.get(statement, [])
    return {
        "statement": statement,
        "labels": [f.row_label for f in facts if f.row_label],
        "chunk_id": chunk_ids[0] if chunk_ids else (statement_chunks[0].chunk_id if statement_chunks else None),
        "filing_year": fiscal_year,
        "status": result.status.value,
        "source": result.source,
        "reason": result.reason,
        "concepts": list(chosen.concepts) if chosen else [],
    }


def place(result: ExtractionResult, results: Dict[Tuple[str, str], FieldResult], tree: FilingTree,
          fiscal_year: int) -> None:
    """Writes every resolved value the result does not hold yet (newest filing first) and its provenance."""
    years = year_of_period(tree, fiscal_year)
    for (name, period), field_result in results.items():
        year = years.get(period)
        if year is None:
            continue
        role = FIELD_ROLES[name]
        key = f"FY{year}.{name}"
        if key in result.field_provenance and result.field_provenance[key]["status"] == "picked":
            continue
        result.field_provenance[key] = _provenance(field_result, role.statement, fiscal_year, tree)
        if field_result.value is None:
            continue
        value = field_result.value / MILLION
        if role.statement == "balance_sheet" or name in ANNUAL_ALIASES:
            result.balance.setdefault(year, {})[name] = value
        if role.statement != "balance_sheet":
            result.annual.setdefault(year, {})[ANNUAL_ALIASES.get(name, name)] = value


def finish(result: ExtractionResult, target_years: List[int], trees: List[FilingTree]) -> ExtractionResult:
    """The audit window, missing fields, warnings, clean tables and citations, as the names extractor builds them."""
    fiscal_year = result.fiscal_year
    years: List[int] = []
    for year in sorted(target_years, reverse=True):
        values = result.annual.get(year, {})
        missing = [f for f in REQUIRED_ANNUAL_FIELDS if values.get(f) is None]
        if not missing:
            years.insert(0, year)
            continue
        if year == fiscal_year or not years:
            result.missing_fields.extend(f"FY{year}.{m}" for m in missing)
        else:
            result.warnings.append(f"FY{year} excluded from the audit window (missing: {', '.join(missing)}).")
        break
    result.years = years

    latest_balance = result.balance.get(fiscal_year, {})
    latest = result.annual.get(fiscal_year, {})
    for name in REQUIRED_BALANCE_FIELDS:
        if latest_balance.get(name) is None:
            result.missing_fields.append(f"FY{fiscal_year}.balance_sheet.{name}")
    if all(latest_balance.get(name) is None for name in SHARE_COUNT_FIELDS):
        result.missing_fields.append(f"FY{fiscal_year}.share_count (weighted diluted or period-end)")
    elif latest_balance.get("weighted_diluted_shares") is None:
        result.warnings.append(f"FY{fiscal_year}: weighted diluted shares not found; period-end count only.")
    for name in LATEST_YEAR_CHECKS:
        if latest.get(name) is None and not (name == "gross_profit" and latest.get("cost_of_revenue") is not None):
            result.missing_fields.append(f"FY{fiscal_year}.{name}")
    for name in ("current_assets", "current_liabilities"):
        if latest_balance.get(name) is None:
            result.missing_fields.append(f"FY{fiscal_year}.balance_sheet.{name}")

    for tree in trees:
        for kind in STATEMENT_KINDS:
            for chunk in tree.statement_tables.get(kind, [])[:1]:
                if tree is trees[0]:
                    grid = parse_statement_table(chunk.markdown, chunk_id=chunk.chunk_id, filing_year=tree.fiscal_year)
                    if grid.periods and grid.value_rows:
                        result.clean_tables[kind] = render_clean_statement(grid)
                result.citations.append({"chunk_id": chunk.chunk_id, "item": "Item 8", "fiscal_year": tree.fiscal_year,
                                         "sub_section": "", "statement_type": kind})
    return result


def to_extraction_result(results: Dict[Tuple[str, str], FieldResult], tree: FilingTree, fiscal_year: int,
                         target_years: List[int]) -> ExtractionResult:
    """One filing's resolved fields as an ExtractionResult."""
    result = ExtractionResult(fiscal_year=fiscal_year)
    place(result, results, tree, fiscal_year)
    return finish(result, target_years, [tree])
