"""Made-up filings for the one-off tests: an income statement and one note whose table prints the proposed items, or
paragraphs that tell of them."""

from dataclasses import replace

from app.agents.specialized.financial_auditor.modules.earnings_normalization import (
    NormalizationAdjustment,
    decide_direction_and_place,
)
from tests.financial_auditor.context.tagged.trees import PERIOD_END, PRIOR_END, make_tree

YEAR = 2031
NOTE = "note"
IN_TEXT = {"chunk_id": None, "row_label": ""}
OPERATING, PRETAX, NET = ("OperatingIncomeLoss", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItems",
                          "NetIncomeLoss")
STATEMENT = [("Revenues", 1000), ("CostsAndExpenses", 800), (OPERATING, 200), ("OtherNonoperatingIncomeExpense", 20),
             (PRETAX, 220), ("IncomeTaxExpenseBenefit", 44), (NET, 176)]
LINKS = [(OPERATING, "Revenues", 1.0), (OPERATING, "CostsAndExpenses", -1.0), (PRETAX, OPERATING, 1.0),
         (PRETAX, "OtherNonoperatingIncomeExpense", 1.0), (NET, PRETAX, 1.0), (NET, "IncomeTaxExpenseBenefit", -1.0)]


def filing(*rows, links=(), operating_line=True, cash_flow=False):
    """`rows`: (tag, value in $ millions, printed label) or the same with options, all in the note's table."""
    statement = STATEMENT if operating_line else [row for row in STATEMENT if row[0] != OPERATING]
    kept = [link for link in LINKS if operating_line or OPERATING not in link]
    noted = [(tag, value, {"chunk_id": NOTE, "row_label": label, **(more[0] if more else {})})
             for tag, value, label, *more in rows]
    statements = {"income_statement": statement, **({"cash_flow": [(NET, 176)]} if cash_flow else {})}
    return make_tree(statements, calcs=[*kept, *links], notes={"Note": noted})


def with_text(tree, *paragraphs, **marked):
    """The filing with these paragraphs (chunks "p0", "p1", ...) after the note's table. A tag that only a paragraph
    gives is a row of `filing` with the option IN_TEXT. `marked`: the text of the note's table chunk."""
    texts = {**marked, **{f"p{number}": text for number, text in enumerate(paragraphs)}}
    return replace(tree, texts=texts, prose=tuple(paragraphs))


def item(amount, label="Item", year=YEAR, direction="inflated_reported_earnings", affects="operating_income"):
    """As the judge proposes it; the direction and place given here must never matter."""
    return NormalizationAdjustment(fiscal_year=year, label=label, amount=amount, direction=direction, affects=affects,
                                   rationale="The judge's own words.", source_chunk_id=NOTE)


def decide(tree, table, *items, operating_income_printed=False):
    return decide_direction_and_place(list(items), tree, YEAR, {NOTE: table}, operating_income_printed)


def decided(tree, table, one, **more):
    """("raised" | "lowered", place) of one item, or the reason it was rejected."""
    accepted, rejected = decide(tree, table, one, **more)
    if rejected:
        return rejected[0]["rejection"]
    return "raised" if accepted[0].signed_effect > 0 else "lowered", accepted[0].affects


__all__ = ["IN_TEXT", "NET", "NOTE", "OPERATING", "PERIOD_END", "PRETAX", "PRIOR_END", "YEAR", "decide", "decided", "filing", "item", "with_text"]
