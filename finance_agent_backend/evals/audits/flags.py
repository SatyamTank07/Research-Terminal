"""Compares the warnings the Auditor gives for the latest year with the answer key's three questions.

Findings are made by code, not by the model, so each wrong one is named with its rule and the limit behind it. Several
findings on one question count once. A question whose lines the Auditor could not read is not scored: its silence is no
answer.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from app.agents.specialized.financial_auditor import FinancialAuditOutput
from app.agents.specialized.financial_auditor.context.gaps import NOT_REPORTED
from app.agents.specialized.financial_auditor.findings import ForensicFinding
from app.agents.specialized.financial_auditor.modules.cash_conversion import thresholds as cash_limits
from app.agents.specialized.financial_auditor.modules.revenue_quality import thresholds as receivables_limits
from app.agents.specialized.financial_auditor.modules.working_capital import thresholds as working_capital_limits
from evals.audits.labels import CASH, DEBATABLE, INVENTORY, RECEIVABLES, WARNING, FilingLabels, FlagLabel
from evals.audits.one_offs import share

RIGHT_WARNING, FALSE_ALARM, MISSED_WARNING, RIGHTLY_SILENT, NOT_CHECKED, NOT_SCORED = (
    "right warning", "false alarm", "missed warning", "rightly silent", "not checked by the Auditor",
    "debatable, not scored")


@dataclass(frozen=True)
class Rule:
    """One of the Auditor's checks, and the question it answers."""

    code: str
    question: str
    limit: str
    metric: Optional[str] = None  # needed when one code answers two questions


LEFT_OUT = ", without what came with companies bought in the year"
DAYS = f"are more than {working_capital_limits.WORKING_CAPITAL_DAYS_THRESHOLD_PCT:g}% above the year before{LEFT_OUT}"
NOT_BACKED = f"under {cash_limits.CASH_BACKING_MIN_PCT:g}% of net income"
RULES = (
    Rule("RECEIVABLES_DIVERGENCE", RECEIVABLES,
         f"receivables grow over {receivables_limits.RECEIVABLES_MIN_GROWTH_PCT:g}% and over "
         f"{receivables_limits.RECEIVABLES_GROWTH_GAP_THRESHOLD_PP:g} points faster than sales{LEFT_OUT}"),
    Rule("WORKING_CAPITAL_DETERIORATION", RECEIVABLES, f"days of sales in receivables {DAYS}", "dso_change_pct"),
    Rule("INVENTORY_ACCUMULATION", INVENTORY,
         f"inventory grows over {working_capital_limits.INVENTORY_MIN_GROWTH_PCT:g}% and over "
         f"{working_capital_limits.INVENTORY_GROWTH_GAP_THRESHOLD_PP:g} points faster than sales{LEFT_OUT}"),
    Rule("WORKING_CAPITAL_DETERIORATION", INVENTORY, f"days of cost in inventory {DAYS}", "dio_change_pct"),
    Rule("EARNINGS_QUALITY_DIVERGENCE", CASH, f"net income rises while operating cash flow falls, to {NOT_BACKED}"),
    Rule("CHRONIC_ACCRUAL_DEFICIT", CASH,
         f"operating cash flow is below net income in every one of two or more years, and over all of them {NOT_BACKED}"),
    Rule("HIGH_ACCRUALS", CASH,
         f"net income less operating cash flow is over {cash_limits.SLOAN_ACCRUALS_THRESHOLD_PCT:g}% of average total assets, and cash is {NOT_BACKED}"),
    Rule("WEAK_CASH_CONVERSION", CASH,
         f"free cash flow is under {cash_limits.FCF_CONVERSION_WEAK_PCT:g}% of net income in every one of two or more years with a profit"),
)
# The lines each question rests on, for the latest year and the year before.
LINES_NEEDED = {RECEIVABLES: ("accounts_receivable", "revenue"), INVENTORY: ("inventories", "revenue"),
                CASH: ("net_income", "operating_cash_flow")}
# Findings that answer none of the three questions. A test holds that every code stands here or in RULES.
OTHER_CODES = frozenset((
    "NEGATIVE_BOOK_EQUITY", "NON_CORE_INCOME_DEPENDENCE", "TAX_ANOMALY", "SBC_INTENSITY", "CAPEX_DRIVEN_FCF", "UNDERINVESTMENT",
    "SHARE_DILUTION", "NEGATIVE_OPERATING_LEVERAGE", "MARGIN_COMPRESSION", "DATA_QUALITY",
))


@dataclass(frozen=True)
class FlagResult:
    label: FlagLabel
    findings: Tuple[ForensicFinding, ...]
    outcome: str
    unread: Tuple[str, ...] = ()  # lines of the question that the Auditor could not read


def unread_lines(label: FlagLabel, filing: FilingLabels, audit: FinancialAuditOutput) -> Tuple[str, ...]:
    """A line that the filing does not print is no unread line."""
    if label.line == "none":
        return ()
    quality, found = audit.data_quality, []
    for year in (filing.fiscal_year - 1, filing.fiscal_year):
        for line in LINES_NEEDED[label.question]:
            name = f"FY{year}.{line}"
            status = str(quality.field_provenance.get(name, {}).get("status") or "")
            if status.startswith("gap") or (name in quality.missing_fields and status != NOT_REPORTED):
                found.append(name)
    return tuple(found)


def rule_of(finding: ForensicFinding) -> Optional[Rule]:
    return next((rule for rule in RULES if rule.code == finding.code and rule.metric in (None, finding.metric)), None)


def grade_flags(filing: FilingLabels, audit: FinancialAuditOutput) -> List[FlagResult]:
    latest = [finding for finding in audit.forensic_findings if finding.fiscal_year == filing.fiscal_year]
    results = []
    for label in filing.flags:
        raised = tuple(f for f in latest if (rule := rule_of(f)) is not None and rule.question == label.question)
        unread = unread_lines(label, filing, audit)
        if label.verdict == DEBATABLE:
            outcome = NOT_SCORED
        elif unread and not raised:
            outcome = NOT_CHECKED
        elif label.verdict == WARNING:
            outcome = RIGHT_WARNING if raised else MISSED_WARNING
        else:
            outcome = FALSE_ALARM if raised else RIGHTLY_SILENT
        results.append(FlagResult(label, raised, outcome, unread))
    return results


def describe_flag(result: FlagResult) -> List[str]:
    lines = [f"  {result.outcome.upper()}: {result.label.question} (key: {result.label.verdict})"]
    if result.outcome == NOT_CHECKED:
        lines.append(f"      it could not read {', '.join(result.unread)}")
    if result.outcome in (FALSE_ALARM, MISSED_WARNING):
        lines.append(f"      key: {result.label.reason}")
    for finding in result.findings:
        rule = rule_of(finding)
        value = "" if finding.value is None else f", measured {finding.metric} = {finding.value:g}"
        lines.append(f"      {finding.code} ({finding.severity}): warns when {rule.limit}{value}")
    if result.outcome == MISSED_WARNING:
        lines += [f"      {rule.code} stayed silent: warns when {rule.limit}"
                  for rule in RULES if rule.question == result.label.question]
    return lines


def describe_flag_scores(results: Sequence[FlagResult]) -> List[str]:
    count = {outcome: sum(r.outcome == outcome for r in results)
             for outcome in (RIGHT_WARNING, FALSE_ALARM, MISSED_WARNING, RIGHTLY_SILENT, NOT_CHECKED, NOT_SCORED)}
    return [
        f"  flags: {', '.join(f'{n} {outcome}' for outcome, n in count.items())}",
        f"  warnings given: {share(count[RIGHT_WARNING], count[RIGHT_WARNING] + count[FALSE_ALARM], 'are right')}",
        f"  warnings needed: {share(count[RIGHT_WARNING], count[RIGHT_WARNING] + count[MISSED_WARNING], 'were given')}",
    ]
