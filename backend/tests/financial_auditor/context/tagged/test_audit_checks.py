"""The identities a tagged filing's audit reports: held on the values in use, failed with the values removed."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from app.agents.specialized.financial_auditor.context import tagged
from app.agents.specialized.financial_auditor.context.tagged.audit_checks import WORDING
from app.agents.specialized.financial_auditor.context.tagged.maths import IDENTITIES
from app.agents.specialized.financial_auditor.context.tagged.resolve import Status
from app.agents.specialized.financial_auditor.modules.statement_integrity import assess_statement_integrity
from tests.financial_auditor.context.tagged.trees import PERIOD_END, SHARES, make_tree

PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
OCF, ICF, FCF = (f"NetCashProvidedByUsedIn{name}Activities" for name in ("Operating", "Investing", "Financing"))
CASH_CHANGE = ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecrease"
               "IncludingExchangeRateEffect")
GUESSED_GROSS_PROFIT = """CONSOLIDATED STATEMENTS OF EARNINGS (in millions)

| | 2031 | 2030 |
|---|---|---|
| Net revenues | 1,000 | 900 |
| Gross margin | 300 | 250 |
"""


def filing(income=(), cash_change=50, income_table=""):
    """A filing without a gross profit line whose balance sheet, tax line and cash flow add up."""
    return make_tree({
        "income_statement": [("Revenues", 1000), ("OperatingIncomeLoss", 300), (PRETAX, 280),
                             ("IncomeTaxExpenseBenefit", 70), ("NetIncomeLoss", 210), *income,
                             ("WeightedAverageNumberOfDilutedSharesOutstanding", 50, SHARES)],
        "balance_sheet": [("CashAndCashEquivalentsAtCarryingValue", 200), ("Assets", 900),
                          ("StockholdersEquity", 400), ("LiabilitiesAndStockholdersEquity", 900)],
        "cash_flow": [(OCF, 250), ("PaymentsToAcquirePropertyPlantAndEquipment", 80), (ICF, -100), (FCF, -100),
                      (CASH_CHANGE, cash_change)],
    }, chunk_markdown={"income_statement": income_table})


def extract(tree, change=None):
    """The filing's extraction; `change` edits the resolved fields as the confidence step would."""
    resolve = tagged.resolve_filing

    def resolved(*args):
        results = resolve(*args)
        for name, edit in (change or {}).items():
            results[(name, PERIOD_END)] = replace(results[(name, PERIOD_END)], **edit)
        return results

    with patch.object(tagged, "load_tree", side_effect=lambda ticker, year: tree if year == 2031 else None), \
            patch.object(tagged, "resolve_filing", side_effect=resolved):
        return tagged.extract_tagged("EXCO", 2031, [2031])


def covered(extraction, status="passed"):
    return [check["covers"] for check in extraction.identity_checks if check["status"] == status]


class AuditChecksTests(unittest.TestCase):
    def test_every_identity_has_its_wording(self):
        self.assertEqual(set(WORDING), {identity.name for identity in IDENTITIES})

    def test_a_filing_without_gross_profit_still_reports_its_checks(self):
        extraction = extract(filing())
        self.assertEqual(covered(extraction), ["balance sheet", "net income", "cash flow"])
        self.assertEqual(covered(extraction, "failed"), [])
        balance = extraction.identity_checks[0]
        self.assertEqual((balance["name"], balance["lhs"], balance["rhs"]),
                         ("FY2031 balance sheet: total assets = total liabilities and equity", 900.0, 900.0))

    def test_net_income_against_itself_is_not_counted(self):
        names = [check["name"] for check in extract(filing()).identity_checks]
        self.assertFalse(any("minority share" in name for name in names))

    def test_a_real_minority_share_is_counted(self):
        tree = make_tree({"income_statement": [("Revenues", 1000), ("ProfitLoss", 220),
                                               ("NetIncomeLossAttributableToNoncontrollingInterest", 10),
                                               ("NetIncomeLoss", 210)]})
        self.assertEqual([check["name"] for check in extract(tree).identity_checks],
                         ["FY2031 net income: net income = consolidated net income - minority share"])

    def test_a_broken_identity_is_a_failure_naming_the_values_removed(self):
        extraction = extract(filing(cash_change=90))
        failed = [check for check in extraction.identity_checks if check["status"] == "failed"]
        self.assertEqual([(c["covers"], c["lhs"], c["rhs"], c["removed_fields"]) for c in failed],
                         [("cash flow", 90.0, 50.0, ["operating_cash_flow"])])
        self.assertNotIn("operating_cash_flow", extraction.annual[2031])

    def test_a_rejected_backup_guess_is_not_a_failure(self):
        extraction = extract(filing(income=[("CostOfRevenue", 600)], income_table=GUESSED_GROSS_PROFIT))
        self.assertEqual(extraction.field_provenance["FY2031.gross_profit"]["status"], Status.GAP_MATHS_BROKE.value)
        self.assertEqual(covered(extraction, "failed"), [])
        self.assertNotIn("gross profit", covered(extraction))

    def test_a_value_the_confidence_step_removed_no_longer_counts_as_checked(self):
        gap = {"value": None, "status": Status.GAP_LOW_CONFIDENCE}
        self.assertNotIn("cash flow", covered(extract(filing(), {"operating_cash_flow": gap})))
        self.assertNotIn("balance sheet", covered(extract(filing(), {"total_assets": gap})))

    def test_a_filing_nothing_can_be_checked_in_has_no_checks(self):
        extraction = extract(make_tree({"income_statement": [("Revenues", 1000)]}))
        self.assertEqual(extraction.identity_checks, [])
        self.assertEqual(assess_statement_integrity(extraction).identity_checks, [])

    def test_the_checks_do_not_decide_whether_the_extraction_is_usable(self):
        extraction = extract(filing(cash_change=90))
        with_checks = assess_statement_integrity(extraction)
        self.assertEqual(with_checks.identity_checks, extraction.identity_checks)
        self.assertFalse(any(check["critical"] for check in with_checks.failed_identity_checks))
        extraction.identity_checks = None
        self.assertEqual(with_checks.is_usable, assess_statement_integrity(extraction).is_usable)


if __name__ == "__main__":
    unittest.main()
