"""What one unreadable or wrong line costs a report: breaks one line at a time on every company whose audit is complete
today, and runs the audit, forecast, valuation and report again. No call is ever paid: every agent takes its fallback.

Three breakages of the latest year's line, put into the extracted values after the extraction's own checks:
  missing  the line could not be read
  zero     it was read as 0
  x1000    it was read in the wrong unit
and "names missing": the same missing line in a filing without tags, read by its row names. Each run uses one extractor
alone; a complete reading by the other would stand in for the broken line and hide what the gap does.

A run passes when nothing crashes, the broken line itself is named as a gap or its wrong value is not used, and every
other line of every year still shows the same value: one that changes, disappears or loses its year fails the run. A
wrong value that is used without a word is a miss, and is counted. Figures that need a missing line and become another
number instead of unknown are listed. A company whose audit has a gap today is not broken further: what its report gives
is listed.

The holdout is left out and never read. Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.extraction.broken_field [--ticker KO] [--show changed|missed|crashed]
"""

import argparse
import copy
import logging
import multiprocessing
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from unittest.mock import patch

from app.agents.pipeline.contract import AgentSkipped, RunContext, Upstream
from app.agents.specialized.financial_auditor import agent_financial_auditor as auditor
from app.agents.specialized.financial_auditor import audit_financial_statements
from app.agents.specialized.financial_auditor.context import ExtractionResult, resolve_audit_window
from app.agents.specialized.financial_auditor.context.extract import NO_ROW, SUMMED_FIELDS
from app.agents.specialized.financial_auditor.context.gaps import INVALID_VALUE
from app.agents.specialized.forecasting_analyst import agent_forecasting_analyst as forecaster
from app.agents.specialized.forecasting_analyst.context import MdnaSection
from app.agents.specialized.lead_synthesizer.agent_lead_synthesizer import LeadSynthesizerAgent
from app.agents.specialized.valuation_specialist.agent_valuation_specialist import ValuationSpecialistAgent
from app.agents.specialized.valuation_specialist.context import MarketInputs
from evals.extraction.filing_check import CACHE_DIR, ingested_10ks
from evals.extraction.llm_cache import cached
from evals.extraction.printing import print_table
from evals.grounding.gateway import KeptPosts
from evals.ingest_eval_set import HOLDOUT

WORKERS = 4
MISSING, ZERO, X1000, NAMES_MISSING = "missing", "zero", "x1000", "names missing"
SHARE_COUNT = "share_count"
SHARE_FIELDS = ("diluted_weighted_shares", "weighted_diluted_shares", "period_end_shares_outstanding")
FIELDS = ("revenue", "cost_of_revenue", "operating_income", "pretax_income", "income_tax_expense", "net_income",
          "operating_cash_flow", "capital_expenditures", "depreciation_amortization", "cash_and_equivalents",
          "marketable_securities", "short_term_debt", "long_term_debt", "stockholders_equity", "total_assets", SHARE_COUNT)
# Lines an audit must name when they are unknown; the others are optional and shown as not available.
NAMED = ("operating_income", "net_income", "operating_cash_flow", "capital_expenditures", "cash_and_equivalents",
         "stockholders_equity", "marketable_securities", "short_term_debt", "long_term_debt", SHARE_COUNT)
# The input lines as the finished audit shows them, by the name of the line they show.
SHOWN = {
    "revenue": "revenue", "gross_profit": "cost_of_revenue", "operating_income": "operating_income",
    "net_income": "net_income", "operating_cash_flow": "operating_cash_flow", "capital_expenditures": "capital_expenditures",
}
SHOWN_BALANCE = {name: name for name in ("cash_and_equivalents", "marketable_securities", "short_term_debt",
                                         "long_term_debt", "stockholders_equity")}
SHOWN_BALANCE["valuation_shares_outstanding"] = SHARE_COUNT
MARKET = MarketInputs(share_price=100.0, share_price_source="fixed for the check", market_cap=None, beta=1.0, beta_source="fixed",
                      risk_free_rate=0.045, risk_free_rate_source="fixed", market_data_source="fixed")
TODAY = date(2026, 12, 25)


@dataclass
class Report:
    """One run: the outputs, or what crashed; a skipped step keeps its reason."""

    outputs: Dict[str, Any] = field(default_factory=dict)
    skipped: Dict[str, str] = field(default_factory=dict)
    crashed: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Outcome:
    ticker: str
    line: str
    breakage: str
    verdict: str  # recovered | named | not_shown | not_used | refused | missed | changed | crashed
    detail: str = ""


PASSES = ("recovered", "named", "not_shown", "not_used", "refused")


# ----------------------------------------------------------------------
# Breaking one line
# ----------------------------------------------------------------------
def break_line(extraction: ExtractionResult, line: str, breakage: str) -> Optional[ExtractionResult]:
    """A copy with the latest year's `line` broken, or None when there is nothing to break."""
    broken, year = copy.deepcopy(extraction), extraction.fiscal_year
    names = SHARE_FIELDS if line == SHARE_COUNT else (line,)
    hit = False
    for values in (broken.annual.get(year, {}), broken.balance.get(year, {})):
        for name in names:
            if not values.get(name):
                continue
            hit = True
            if breakage in (MISSING, NAMES_MISSING):
                del values[name]
            else:
                values[name] = 0.0 if breakage == ZERO else values[name] * 1000.0
    if not hit:
        return None
    if breakage in (MISSING, NAMES_MISSING):
        for name in names:
            if breakage == MISSING:
                broken.field_provenance[f"FY{year}.{name}"] = {"status": "gap: broken on purpose", "filing_year": year}
            elif name in SUMMED_FIELDS:  # the row names say when these have no row, and leave no record of another line
                broken.field_provenance[f"FY{year}.{name}"] = {"status": NO_ROW, "filing_year": year, "labels": []}
        if line in (*auditor_required(), SHARE_COUNT):
            broken.years = []  # what the extraction itself does with a year that misses a required line
    return broken


def auditor_required() -> Tuple[str, ...]:
    from app.agents.specialized.financial_auditor.context.extract import REQUIRED_ANNUAL_FIELDS
    return tuple(REQUIRED_ANNUAL_FIELDS)


# ----------------------------------------------------------------------
# One company
# ----------------------------------------------------------------------
class Company:
    """One company's latest filing: its tables and tagged values are read once, then every run replays them."""

    def __init__(self, ticker: str, years: List[int]):
        self.ticker, self.years = ticker, sorted(years, reverse=True)
        self.run = RunContext(
            ticker=ticker, company_name=ticker, fiscal_year=self.years[0], available_fiscal_years=tuple(self.years),
            document_id=None, user_query="", route="full_10k_report", year_substituted=False, valuation_overrides={},
            terminal_growth_rate=0.025, valuation_date=TODAY)
        year, window = self.years[0], resolve_audit_window(self.years[0], self.years)
        self.window = window
        self.fetched = {name: getattr(auditor, name)(ticker, year, self.years) for name in (
            "fetch_statement_tables", "fetch_debt_note_tables", "fetch_supporting_tables")}
        self.tagged = auditor.extract_tagged(ticker, year, window, layers=auditor.TAGGED_LAYERS, llm=cached(), cache_dir=CACHE_DIR)
        self.names = auditor.FinancialAuditorAgent._extract_names(*self.fetched.values(), ticker, year, window, self.tagged)[0]

    @contextmanager
    def replayed(self, reading: ExtractionResult) -> Iterator[None]:
        def tagged(*args: Any) -> Optional[ExtractionResult]:
            return copy.deepcopy(reading) if reading.extractor == "tagged" else None

        def names(*args: Any) -> Tuple[Optional[ExtractionResult], Any]:
            if reading.extractor == "tagged":
                return None, None
            own = copy.deepcopy(reading)
            return own, auditor.assess_statement_integrity(own)

        with patch.object(auditor.FinancialAuditorAgent, "_extract_tagged", tagged), \
                patch.object(auditor.FinancialAuditorAgent, "_extract_names", names), \
                patch.object(auditor, "fetch_footnote_tables", lambda *a: []), \
                patch.multiple(auditor, **{name: (lambda *a, _v=v: _v) for name, v in self.fetched.items()}), \
                patch.object(forecaster, "read_mdna_section", lambda *a: MdnaSection(chunks=(), located_by="no_context")):
            yield

    def report(self, reading: ExtractionResult) -> Report:
        """The audit, forecast, valuation and report over `reading`; a crash in one step is kept and ends the run."""
        result = Report()
        steps = {
            "financial_audit": lambda: audit_financial_statements(self.run, Upstream({}, frozenset())),
            "forecast": lambda: forecaster.forecast_cash_flows(self.run, Upstream(
                result.outputs, frozenset(("financial_audit", "business_moat", "risk_audit")))),
            "dcf_valuation": lambda: ValuationSpecialistAgent().value(
                self.ticker, self.run.fiscal_year, result.outputs["financial_audit"], result.outputs["forecast"], MARKET,
                terminal_growth_rate=0.025, valuation_date=TODAY, balance_sheet_date=None),
            "report": lambda: LeadSynthesizerAgent().synthesize(
                ticker=self.ticker, company_name=self.ticker, fiscal_year=self.run.fiscal_year,
                financial_audit=result.outputs["financial_audit"], forecast=result.outputs.get("forecast"),
                dcf_valuation=result.outputs.get("dcf_valuation")),
        }
        with self.replayed(reading):
            for name, step in steps.items():
                if name == "dcf_valuation" and "forecast" not in result.outputs:
                    continue
                try:
                    result.outputs[name] = step()
                except AgentSkipped as skipped:
                    result.skipped[name] = str(skipped)
                except Exception as e:
                    result.crashed[name] = f"{type(e).__name__}: {e}"
                    if name == "financial_audit":
                        break
        return result


# ----------------------------------------------------------------------
# Grading
# ----------------------------------------------------------------------
def shown_lines(audit: Any) -> Dict[Tuple[int, str], Optional[float]]:
    """{(year, line): value} of every input line the finished audit shows."""
    lines = {(y.fiscal_year, line): getattr(y, attr) for y in audit.multi_year_history for attr, line in SHOWN.items()}
    year = audit.balance_sheet.fiscal_year
    lines.update({(year, line): getattr(audit.balance_sheet, attr) for attr, line in SHOWN_BALANCE.items()})
    return lines


def figures(audit: Any) -> Dict[str, float]:
    """Every number of the finished audit by its path, a year's row by its year; findings and diagnostics left out."""
    found: Dict[str, float] = {}

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(inner, f"{path}.{key}" if path else key)
        elif isinstance(value, list):
            for i, inner in enumerate(value):
                year = inner.get("fiscal_year") if isinstance(inner, dict) else None
                walk(inner, f"{path}[{year or i}]")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            found[path] = float(value)

    walk(audit.model_dump(exclude={"data_quality", "forensic_findings", "citations", "prose_counts", "fiscal_year"}), "")
    return found


def changed_figures(before: Dict[str, float], after: Dict[str, float]) -> List[str]:
    """The paths whose number is another number now; one that became unknown is no change."""
    return [path for path, value in before.items()
            if path in after and abs(after[path] - value) > 1e-6 * max(1.0, abs(value))]


def named_lines(audit: Any) -> Set[str]:
    """The latest year's lines the audit itself names as unread, refused or removed by a failed check."""
    dq, year = audit.data_quality, audit.balance_sheet.fiscal_year
    named = {line for y, line, _ in dq.required_gaps() if y == year} | set(audit.balance_sheet.unreadable_debt)
    if audit.balance_sheet.uncounted_securities:
        named.add("marketable_securities")
    named |= {key.partition(".")[2] for key, entry in dq.field_provenance.items()
              if key.startswith(f"FY{year}.") and entry.get("status") == INVALID_VALUE}
    for check in dq.identity_checks:
        if check.get("status") == "failed":
            named.update(check.get("removed_fields") or [])
    return named


def grade(line: str, breakage: str, year: int, base: Report, report: Report) -> Tuple[str, str]:
    if report.crashed:
        step, why = next(iter(report.crashed.items()))
        if line == "revenue" and any(reason in why for reason in ("no revenue for", "needs positive base-year revenue")):
            return "refused", why[:90]  # nothing can be built without revenue: the step ends with that reason
        return "crashed", f"{step}: {why[:160]}"
    audit = report.outputs["financial_audit"]
    before, after = shown_lines(base.outputs["financial_audit"]), shown_lines(audit)
    needs = {"revenue": ("revenue", "cost_of_revenue")}.get(line, (line,))  # gross profit is worked out from revenue
    other = [f"FY{y} {name}" + (" lost" if after.get((y, name)) is None else "") for (y, name), value in before.items()
             if not (y == year and name in needs) and value is not None and after.get((y, name)) != value]
    if after.get((year, "cash_and_equivalents")) is None and before.get((year, "marketable_securities")) == 0.0:
        other = [o for o in other if o != f"FY{year} marketable_securities lost"]  # $0 is only shown beside a cash figure
    if other:
        return "changed", ", ".join(other)
    names = SHARE_FIELDS + (SHARE_COUNT,) if line == SHARE_COUNT else (line,)
    named = bool((named_lines(audit) - named_lines(base.outputs["financial_audit"])) & set(names))
    if breakage in (MISSING, NAMES_MISSING):
        shown = after.get((year, line))
        if shown is not None:  # read from another place in the filing: right, or a miss
            right = shown == before.get((year, line))
            return ("recovered", "") if right else ("missed", f"shown as {shown:,.1f}")
        return ("named", "") if named else (("missed", "not named") if line in NAMED else ("not_shown", ""))
    value = after.get((year, line))
    if (year, line) in after and value is None:
        return "not_used", ""
    return ("named", "") if named else ("missed", "used without a word")


def describe(report: Report) -> str:
    """What the report gives as it stands: its gaps, and how far the forecast and the valuation got."""
    audit = report.outputs.get("financial_audit")
    if audit is None:
        return f"no audit ({next(iter(report.crashed.values()), '')[:120]})"
    valuation = report.outputs.get("dcf_valuation")
    if valuation is None:
        reached = report.skipped.get("forecast") or f"no valuation ({report.crashed})"
    else:
        reached = valuation.per_share_gap or "fair value per share"
    return f"{audit.data_quality.extractor}; gaps: {', '.join(audit.data_quality.missing_fields) or 'none'}; {reached}"


def check_company(ticker: str, years: List[int]) -> Tuple[List[Outcome], Counter, str]:
    """Every breakage of one company, how often each derived figure became another number when a line was missing, and
    for a company that is not complete today what its report gives instead."""
    logging.disable(logging.CRITICAL)
    with KeptPosts(pay=False).installed():  # refuses every call that is not on disk
        company = Company(ticker, years)
        by_names = check_names(company)
        base = company.report(company.tagged)
        audit = base.outputs.get("financial_audit")
        if audit is None or audit.data_quality.extractor != "tagged" or audit.data_quality.required_gaps():
            return by_names, Counter(), describe(base)
        if base.crashed:
            raise RuntimeError(f"the whole report crashes: {base.crashed}")
        outcomes, moved = [], Counter()
        whole = figures(audit)
        for line in FIELDS:
            for breakage in (MISSING, ZERO, X1000):
                broken = break_line(company.tagged, line, breakage)
                if broken is None:
                    continue
                report = company.report(broken)
                verdict, detail = grade(line, breakage, company.run.fiscal_year, base, report)
                outcomes.append(Outcome(ticker, line, breakage, verdict, detail))
                if breakage == MISSING and verdict in ("named", "not_shown", "missed"):
                    moved.update((line, path.split("[")[0] + path.partition("]")[2])
                                 for path in changed_figures(whole, figures(report.outputs["financial_audit"])))
        return outcomes + by_names, moved, ""


def check_names(company: Company) -> List[Outcome]:
    """Every line missing from the row-names reading, when that reading alone gives a complete audit."""
    if company.names is None:
        return []
    base = company.report(company.names)
    audit = base.outputs.get("financial_audit")
    if audit is None or audit.data_quality.required_gaps() or base.crashed:
        return []
    outcomes = []
    for line in FIELDS:
        broken = break_line(company.names, line, NAMES_MISSING)
        if broken is not None:
            verdict, detail = grade(line, NAMES_MISSING, company.run.fiscal_year, base, company.report(broken))
            outcomes.append(Outcome(company.ticker, line, NAMES_MISSING, verdict, detail))
    return outcomes


# ----------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------
def companies(ticker: Optional[str] = None) -> Dict[str, List[int]]:
    found: Dict[str, List[int]] = {}
    for name, year in ingested_10ks():
        if name not in HOLDOUT and ticker in (None, name):
            found.setdefault(name, []).append(year)
    return found


Result = Tuple[str, List[Outcome], Counter, str]


def _check(item: Tuple[str, List[int]]) -> Result:
    try:
        return item[0], *check_company(*item)
    except Exception as e:  # a company the check itself cannot read is listed, never skipped in silence
        return item[0], [], Counter(), f"CHECK FAILED: {type(e).__name__}: {e}"


def print_results(results: List[Result], show: Optional[str]) -> None:
    outcomes = [o for _, found, _, _ in results for o in found]
    tagged, names = ({o.ticker for o in outcomes if (o.breakage == NAMES_MISSING) == by} for by in (False, True))
    print(f"{len(tagged)} companies with a complete tagged audit, {len(names)} by row names, {len(outcomes)} broken runs, nothing paid.")
    print("Not broken further (the tags alone give no complete audit; the row names may, and are off here):")
    for ticker, _, _, note in results:
        if note:
            print(f"  {ticker}: {note}")
    verdicts = [*PASSES, "missed", "changed", "crashed"]
    counts: Dict[Tuple[str, str], Counter] = {}
    for o in outcomes:
        counts.setdefault((o.breakage, o.line), Counter())[o.verdict] += 1
    order = {b: i for i, b in enumerate((MISSING, NAMES_MISSING, ZERO, X1000))}
    rows = [[breakage, line, *(str(c[v] or "") for v in verdicts)]
            for (breakage, line), c in sorted(counts.items(), key=lambda kv: order[kv[0][0]])]
    print_table(["breakage", "line", *verdicts], rows)
    for breakage in order:
        total = Counter(o.verdict for o in outcomes if o.breakage == breakage)
        print(f"{breakage}: {sum(total[v] for v in PASSES)} of {sum(total.values())} pass; "
              f"missed {total['missed']}, changed {total['changed']}, crashed {total['crashed']}")
    moved = sum((m for _, _, m, _ in results), Counter())
    if moved:
        print("Figures that became another number, not unknown, when a line was missing (figure, line, companies):")
        for (line, path), n in moved.most_common():
            print(f"  {path} without {line}: {n}")
    for o in outcomes:
        if o.verdict == show:
            print(f"  {o.ticker} {o.breakage} {o.line}: {o.detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker")
    parser.add_argument("--show", choices=["missed", "changed", "crashed"])
    args = parser.parse_args()
    if args.ticker and args.ticker.upper() in HOLDOUT:
        parser.error("a holdout company is never read by this check")
    items = list(companies(args.ticker and args.ticker.upper()).items())
    # Fresh processes: a forked one would share this one's database connection.
    with multiprocessing.get_context("spawn").Pool(min(WORKERS, len(items))) as pool:
        print_results(sorted(pool.imap_unordered(_check, items)), args.show)


if __name__ == "__main__":
    main()
