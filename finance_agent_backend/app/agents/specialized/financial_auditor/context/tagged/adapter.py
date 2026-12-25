"""Resolved fields -> the `ExtractionResult` the Auditor reads from the names extractor, so the switch after part E is a
swap: the same years, keys (in millions), audit window, missing fields and warnings. Each field's provenance also
carries its status, source, reason and tagged concepts."""

from datetime import date
from typing import Dict, List, Optional, Set, Tuple

from app.agents.specialized.financial_auditor.context.audit_inputs import UncountedSecurities, name_uncounted
from app.agents.specialized.financial_auditor.context.extract import (
    CROSS_FILING_TOLERANCE_PCT,
    DEBT_FIELDS,
    LATEST_YEAR_FIELDS,
    REQUIRED_BALANCE_FIELDS,
    SHARE_COUNT_FIELDS,
    ExtractionResult,
    percent_difference,
    window_fields,
)
from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES, securities_apart, whole_debt
from app.agents.specialized.financial_auditor.context.tagged.resolve import FieldResult, Status
from app.agents.specialized.financial_auditor.context.tagged.roles import Unresolved
from app.services.financial_tables import parse_statement_table, render_clean_statement
from app.services.statement_tree import STATEMENT_KINDS, FilingTree

MILLION = 1e6
DAYS_PER_YEAR = 365.25
YEAR_END_DRIFT_DAYS = 15
# The Auditor keeps weighted diluted shares under two names: with the annual figures and with the balance sheet.
ANNUAL_ALIASES = {"weighted_diluted_shares": "diluted_weighted_shares"}


def year_of_period(tree: FilingTree, fiscal_year: int) -> Dict[str, int]:
    """Each fiscal-year end of the filing -> its fiscal year, by whole years back from the newest (the filing's own).
    A twelve-month period ending elsewhere in the year (a note's trailing period) is no fiscal year and is left out;
    52/53-week years drift a few days a year, well inside the half-month allowed."""
    if not tree.periods:
        return {}
    newest = date.fromisoformat(tree.periods[0])
    out = {}
    for period in tree.periods:
        days = (newest - date.fromisoformat(period)).days
        back = round(days / DAYS_PER_YEAR)
        if abs(days - back * DAYS_PER_YEAR) <= YEAR_END_DRIFT_DAYS:
            out[period] = fiscal_year - back
    return out


def _provenance(result: FieldResult, statement: str, fiscal_year: int, tree: FilingTree) -> dict:
    chosen = result.chosen
    facts = chosen.facts if chosen else ()
    chunk_ids = [f.chunk_id for f in facts if f.chunk_id]
    statement_chunks = tree.statement_tables.get(statement, [])
    entry = {
        "statement": statement,
        "labels": [f.row_label for f in facts if f.row_label],
        "chunk_id": chunk_ids[0] if chunk_ids else (statement_chunks[0].chunk_id if statement_chunks else None),
        "filing_year": fiscal_year,
        "status": result.status.value,
        "source": result.source,
        "reason": result.reason,
        "concepts": list(chosen.concepts) if chosen else [],
    }
    if chosen is not None and chosen.source.value == "derived":  # not printed: say how it was computed
        entry["derived"] = chosen.provenance
    if chosen is not None and chosen.caution:
        entry["caution"] = chosen.caution
    if result.review is not None:  # layers 5-6 ran on this pick
        entry.update(confidence=result.review.confidence, flag=result.review.flag,
                     decision=result.review.decision, confidence_ran=result.review.ran)
    return entry


def printed_years(tree: FilingTree, fiscal_year: int) -> Dict[str, Set[int]]:
    """Statement kind -> the fiscal years its statement prints: a period at least half the lines of its newest period
    carry with a fact printed in the statement's own table (a value tagged in another statement does not count)."""
    out: Dict[str, Set[int]] = {}
    years = year_of_period(tree, fiscal_year)
    for kind in STATEMENT_KINDS:
        role = tree.statement_role(kind)
        if role is None:
            continue
        chunks = {chunk.chunk_id for chunk in tree.statement_tables.get(kind, [])}
        counts = {period: sum(1 for line in role.lines if period in line.values
                              and line.values[period].chunk_id in chunks) for period in years}
        newest = max(counts.values(), default=0)
        out[kind] = {years[p] for p, n in counts.items() if n and 2 * n >= newest}
    return out


def _stored(result: ExtractionResult, name: str, year: int) -> Tuple[Optional[float], str]:
    role = FIELD_ROLES[name]
    if role.statement == "balance_sheet":
        return result.balance.get(year, {}).get(name), name
    key = ANNUAL_ALIASES.get(name, name)
    return result.annual.get(year, {}).get(key), key


def _compare(result: ExtractionResult, field_result: FieldResult, name: str, year: int, fiscal_year: int) -> None:
    """An older filing's value for a year a newer filing prints: a restatement candidate when they differ."""
    latest, key = _stored(result, name, year)
    if latest is None or field_result.status is not Status.PICKED:
        return
    older = field_result.value / MILLION
    if percent_difference(latest, older) > CROSS_FILING_TOLERANCE_PCT:
        result.cross_filing_differences.append({
            "statement": FIELD_ROLES[name].statement,
            "field": key,
            "fiscal_year": year,
            "latest_filing_year": result.field_provenance.get(f"FY{year}.{name}", {}).get("filing_year"),
            "latest_value": latest,
            "older_filing_year": fiscal_year,
            "older_value": older,
            "difference_pct": round(percent_difference(latest, older), 2),
        })


def _write(result: ExtractionResult, field_result: FieldResult, name: str, year: int, tree: FilingTree,
           fiscal_year: int) -> None:
    role = FIELD_ROLES[name]
    result.field_provenance[f"FY{year}.{name}"] = _provenance(field_result, role.statement, fiscal_year, tree)
    for bucket in (result.balance, result.annual):  # a newer filing's gap may be replaced: drop its stale value
        bucket.get(year, {}).pop(name, None)
    if field_result.value is None:
        return
    value = field_result.value / MILLION
    if role.statement == "balance_sheet" or name in ANNUAL_ALIASES:
        result.balance.setdefault(year, {})[name] = value
    if role.statement != "balance_sheet":
        result.annual.setdefault(year, {})[ANNUAL_ALIASES.get(name, name)] = value


def _fillable(newest: Optional[dict]) -> bool:
    """A newer filing's gap an older filing may fill: any gap but broken maths (the newer filing's figures for that
    year do not add up, e.g. a restatement read in part; the older, pre-restatement value is no answer)."""
    if newest is None:
        return True
    status = Status(newest["status"])
    return status.is_gap and status is not Status.GAP_MATHS_BROKE


Placement = Tuple[FieldResult, str, int, FilingTree, int]  # (result, field, year, tree, filing year)


def place(result: ExtractionResult, results: Dict[Tuple[str, str], FieldResult], tree: FilingTree,
          fiscal_year: int, printed_by_newer: Optional[Dict[str, Set[int]]] = None) -> List[Placement]:
    """Writes the filing's (`fiscal_year`) resolved fields for the years its statements print; filings come newest
    first. A year a newer filing prints is compared (restatement candidates) and fills only that filing's gaps (never
    one its maths broke; the replaced gap is kept in the provenance). The
    years this filing's statements do not print are returned for `place_unprinted`, after every filing."""
    printed_by_newer = printed_by_newer or {}
    printed_here = printed_years(tree, fiscal_year)
    years = year_of_period(tree, fiscal_year)
    unprinted: List[Placement] = []
    for (name, period), field_result in results.items():
        year = years.get(period)
        if year is None:
            continue
        statement = FIELD_ROLES[name].statement
        current = result.field_provenance.get(f"FY{year}.{name}")
        if year in printed_by_newer.get(statement, set()):
            if current is not None and current["status"] == Status.PICKED.value:
                _compare(result, field_result, name, year, fiscal_year)
            elif field_result.status is Status.PICKED and _fillable(current):
                _write(result, field_result, name, year, tree, fiscal_year)
                if current is not None:
                    result.field_provenance[f"FY{year}.{name}"]["replaced_gap"] = {
                        key: current[key] for key in ("filing_year", "status", "reason")}
        elif year in printed_here.get(statement, set()):
            if current is None or current["status"] != Status.PICKED.value:
                _write(result, field_result, name, year, tree, fiscal_year)
        else:
            unprinted.append((field_result, name, year, tree, fiscal_year))
    return unprinted


def place_unprinted(result: ExtractionResult, unprinted: List[Placement]) -> None:
    """Values a filing tags for years its statements do not print (another statement's opening balance), newest
    filing first, only where no filing's statement gave a value."""
    for field_result, name, year, tree, fiscal_year in unprinted:
        current = result.field_provenance.get(f"FY{year}.{name}")
        if current is None or (field_result.status is Status.PICKED and current["status"] != Status.PICKED.value):
            _write(result, field_result, name, year, tree, fiscal_year)


# The gaps that can mean only the split into short and long is unknown; broken maths puts the lines themselves in doubt.
SPLIT_GAPS = {Status.GAP_AMBIGUOUS.value, Status.GAP_LOW_CONFIDENCE.value}


def add_debt_totals(result: ExtractionResult, trees: List[FilingTree]) -> None:
    """Total debt for each year whose short / long split is a gap on a balance sheet with no current section, read from
    the filing the gap comes from (`whole_debt`). Short and long are then both gaps: with the total known, one part
    read would state the other, which could not be confirmed."""
    for tree in trees:
        for period, year in year_of_period(tree, tree.fiscal_year).items():
            entries = [result.field_provenance.get(f"FY{year}.{name}", {}) for name in DEBT_FIELDS]
            gaps = [entry for entry in entries if entry.get("status") != Status.PICKED.value]
            if not gaps or any(entry.get("status") not in SPLIT_GAPS for entry in gaps) or any(
                    entry.get("filing_year") != tree.fiscal_year for entry in entries):
                continue
            try:
                total = whole_debt(tree, period)
            except Unresolved:
                continue
            for name, entry in zip(DEBT_FIELDS, entries):
                if entry not in gaps:
                    entry.update(status=Status.GAP_LOW_CONFIDENCE.value,
                                 reason="the other part of the debt could not be confirmed, so the split is unknown")
                    result.balance.get(year, {}).pop(name, None)
            read = FieldResult("total_debt", period, total.value, Status.PICKED, total.provenance, total)
            result.balance.setdefault(year, {})["total_debt"] = total.value / MILLION
            result.field_provenance[f"FY{year}.total_debt"] = _provenance(read, "balance_sheet", tree.fiscal_year, tree)


def add_securities_apart(result: ExtractionResult, trees: List[FilingTree]) -> None:
    """For each year whose marketable securities are a gap: what the lines printed as marketable add up to (`counted`)
    and every amount left out (`not_counted`), in the gap's own record. A gap for another reason than an unclear amount
    (broken maths, a pick the review did not confirm) counts nothing."""
    for tree in trees:
        for period, year in year_of_period(tree, tree.fiscal_year).items():
            entry = result.field_provenance.get(f"FY{year}.marketable_securities", {})
            if not str(entry.get("status", "")).startswith("gap") or entry.get("filing_year") != tree.fiscal_year:
                continue
            apart = securities_apart(tree, period)
            left_out = [UncountedSecurities(label=label, amount=value / MILLION, at_least=at_least)
                        for label, value, at_least in apart.unclear]
            if entry["status"] == Status.GAP_AMBIGUOUS.value and left_out:
                entry["counted"] = apart.clear.value / MILLION if apart.clear is not None else None
            elif apart.clear is not None:
                left_out.insert(0, UncountedSecurities(label="marketable securities", amount=apart.clear.value / MILLION))
            entry["not_counted"] = [part.model_dump() for part in left_out]


def _warn_securities(result: ExtractionResult, year: int, record: Dict) -> None:
    left_out = [UncountedSecurities.model_validate(part) for part in record.get("uncounted_securities", [])]
    if not left_out:
        return
    counted = record["marketable_securities"]
    result.missing_fields.append(f"FY{year}.balance_sheet.marketable_securities")
    result.warnings.append(
        f"FY{year}: marketable securities could not be read whole; "
        + (f"${counted:,.1f}M is counted" if counted else "none is counted")
        + f", and liquid cash leaves out {name_uncounted(left_out)}.")


def finish(result: ExtractionResult, target_years: List[int], trees: List[FilingTree]) -> ExtractionResult:
    """The audit window, missing fields, warnings, clean tables and citations, as the names extractor builds them."""
    fiscal_year = result.fiscal_year
    status = result.field_provenance.get(f"FY{fiscal_year}.operating_income", {}).get("status")
    printed = status != Status.NOT_REPORTED.value
    required = window_fields(operating_income_printed=printed)
    if not printed:
        result.missing_fields.append(f"FY{fiscal_year}.operating_income")
    years: List[int] = []
    for year in sorted(target_years, reverse=True):
        values = result.annual.get(year, {})
        missing = [f for f in required if values.get(f) is None]
        if not missing:
            years.insert(0, year)
            continue
        if year == fiscal_year or not years:
            result.missing_fields.extend(f"FY{year}.{m}" for m in missing)
        else:
            result.warnings.append(f"FY{year} excluded from the audit window (missing: {', '.join(missing)}).")
        break
    result.years = years

    add_debt_totals(result, trees)
    add_securities_apart(result, trees)
    latest_balance = result.balance.get(fiscal_year, {})
    latest = result.annual.get(fiscal_year, {})
    for name in REQUIRED_BALANCE_FIELDS:
        if latest_balance.get(name) is None:
            result.missing_fields.append(f"FY{fiscal_year}.balance_sheet.{name}")
    if all(latest_balance.get(name) is None for name in SHARE_COUNT_FIELDS):
        result.missing_fields.append(f"FY{fiscal_year}.share_count (weighted diluted or period-end)")
    elif latest_balance.get("weighted_diluted_shares") is None:
        result.warnings.append(f"FY{fiscal_year}: weighted diluted shares not found; period-end count only.")
    for name in LATEST_YEAR_FIELDS:
        if latest.get(name) is None and not (name == "gross_profit" and latest.get("cost_of_revenue") is not None):
            result.missing_fields.append(f"FY{fiscal_year}.{name}")
    for name in ("current_assets", "current_liabilities"):
        if latest_balance.get(name) is None:
            result.missing_fields.append(f"FY{fiscal_year}.balance_sheet.{name}")
    total_debt = latest_balance.get("total_debt")
    effect = ("total and net debt are unknown, not counted as $0." if total_debt is None else
              f"the balance sheet has no current section, so total debt (${total_debt:,.1f}M) is the sum of its debt lines.")
    for name in result.unreadable_debt(fiscal_year):
        result.missing_fields.append(f"FY{fiscal_year}.balance_sheet.{name}")
        status = result.field_provenance.get(f"FY{fiscal_year}.{name}", {}).get("status")
        result.warnings.append(f"FY{fiscal_year}: {name.replace('_', '-')} could not be read or confirmed ({status}); {effect}")
    record = result.to_balance_sheet_input()
    _warn_securities(result, fiscal_year, record)
    if record.get("unread_noncontrolling_interests"):
        result.missing_fields.append(f"FY{fiscal_year}.balance_sheet.noncontrolling_interests")
        result.warnings.append(f"FY{fiscal_year}: noncontrolling interests could not be read or confirmed.")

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
    place_unprinted(result, place(result, results, tree, fiscal_year))
    return finish(result, target_years, [tree])
