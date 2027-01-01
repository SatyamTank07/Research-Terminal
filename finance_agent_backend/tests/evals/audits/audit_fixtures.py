"""A made-up company's answer key, and audits, matches and findings to hold against it."""

from types import SimpleNamespace

from app.agents.specialized.financial_auditor.findings import ForensicFinding
from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment
from evals.audits.labels import (
    AFTER_TAX,
    BEFORE_TAX,
    BELOW_OPERATING,
    CASH,
    DEBATABLE,
    EXPLAINED,
    INVENTORY,
    LOWERED,
    NORMAL,
    NOTHING_UNUSUAL,
    ONE_OFF,
    OPERATING,
    RAISED,
    RECEIVABLES,
    TAX,
    WARNING,
    FilingLabels,
    FlagLabel,
    OneOffLabel,
    YearBase,
)
from evals.audits.matches import FilingMatches, Held, Match
from evals.filing_quotes import LabelQuote

PROOF = "| Plant write-down | 300 |"


def label(name, amount, verdict=ONE_OFF, effect=LOWERED, place=OPERATING, basis=BEFORE_TAX, year=2025, chunk="c1", **more):
    return OneOffLabel(name, year, verdict, amount, effect, place, basis, amount < 100, name, (LabelQuote(chunk, "Item 8", PROOF),),
                       "why", True, **more)


def flag(question, verdict):
    return FlagLabel(question, verdict, "present", {}, (LabelQuote("c1", "Item 8", PROOF),), f"{question} reason", True)


KEY = FilingLabels("ACME", 2025, tuple(YearBase(year, 10000, 2000, None, 1900, 400, 1500, ()) for year in (2024, 2025)), (
    label("Plant write-down", 300),
    label("Northern plant", 200, part_of="Plant write-down"),
    label("Southern plant", 60, part_of="Plant write-down"),
    label("Stake sale gain", 500, effect=RAISED, place=BELOW_OPERATING),
    label("Tax ruling", 400, effect=RAISED, place=TAX, basis=AFTER_TAX),
    label("Yearly restructuring", 250, NORMAL),
    label("Large lawsuit", 220, DEBATABLE, unusual_amount=100, debatable_why="far larger than before"),
    label("Warehouse fire", 150, year=2024, chunk="c9"),
), (flag(RECEIVABLES, EXPLAINED), flag(INVENTORY, WARNING), flag(CASH, NOTHING_UNUSUAL)))


def item(name, amount, direction="depressed", affects="operating_income", year=2025):
    return NormalizationAdjustment(fiscal_year=year, label=name, amount=amount, direction=f"{direction}_reported_earnings",
                                   affects=affects, source_chunk_id="c1")


def audit(*items, findings=(), margin=23.0, reported=20.0, missing=(), provenance=None):
    years = [SimpleNamespace(fiscal_year=year, normalized_operating_margin_pct=margin,
                             adjustments=[i for i in items if i.fiscal_year == year]) for year in (2024, 2025)]
    history = [SimpleNamespace(fiscal_year=year, operating_margin_pct=reported) for year in (2024, 2025)]
    return SimpleNamespace(earnings_quality=years, multi_year_history=history, forensic_findings=list(findings),
                           data_quality=SimpleNamespace(missing_fields=list(missing), field_provenance=provenance or {}))


def held_by(one, *labels, **more):
    """The reader's match of an item; a label may come with the part of it that is held."""
    holds = tuple(Held(*name) if isinstance(name, tuple) else Held(name) for name in labels)
    return Match(one.fiscal_year, one.label, one.amount, holds, "why", True, **more)


def matches(*made, rows=(), searched=None):
    return FilingMatches({match.key: match for match in made}, tuple(rows), searched)


def finding(code, metric="m", year=2025, value=12.0):
    return ForensicFinding(code=code, severity="medium", fiscal_year=year, metric=metric, value=value, message="")
