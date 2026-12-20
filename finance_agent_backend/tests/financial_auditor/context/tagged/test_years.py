"""Prior years across filings: the newest filing wins for every year its statements print; an older filing fills only
the years they do not (the third balance-sheet year); a year two filings both print with different values is a
restatement candidate, the newest value kept."""

import unittest
from unittest.mock import patch

from app.agents.specialized.financial_auditor.context import tagged
from tests.financial_auditor.context.tagged.trees import PERIOD_END, PRIOR_END, make_tree

OLDEST_END = "2029-12-31"
OCF = "NetCashProvidedByUsedInOperatingActivities"
INVESTING = "NetCashProvidedByUsedInInvestingActivities"
CAPEX = "PaymentsToAcquirePropertyPlantAndEquipment"


def filing(ends, revenue, cash, notes=None, operating_income=None, calcs=()):
    """A filing's three statements: income and cash flow for every end, the balance sheet for the `cash` dates."""
    each = lambda value: {end: value for end in ends}
    income = [("Revenues", revenue), ("OperatingIncomeLoss", operating_income or each(300.0)),
              ("NetIncomeLoss", each(100.0))]
    cash_flow = [("NetIncomeLoss", each(100.0)), (OCF, each(100.0)), (CAPEX, each(50.0)), (INVESTING, each(-50.0))]
    balance = [("CashAndCashEquivalentsAtCarryingValue", cash), ("Assets", {end: 900.0 for end in cash}),
               ("LiabilitiesAndStockholdersEquity", {end: 900.0 for end in cash})]
    calcs = [(OCF, "NetIncomeLoss", 1.0), (INVESTING, CAPEX, -1.0)] + list(calcs)
    return make_tree({"income_statement": income, "cash_flow": cash_flow, "balance_sheet": balance}, calcs,
                     notes=notes, period_end=ends[0])


NEWEST = filing([PERIOD_END, PRIOR_END, OLDEST_END], {PERIOD_END: 1000.0, PRIOR_END: 900.0, OLDEST_END: 800.0},
                {PERIOD_END: 200.0, PRIOR_END: 150.0})


def extracted(filings, target_years=None):
    with patch.object(tagged, "load_tree", side_effect=lambda ticker, year: filings.get(year)):
        return tagged.extract_tagged("EXCO", 2031, target_years)


class PriorYearTests(unittest.TestCase):
    def test_the_newest_filing_wins_for_every_year_it_prints(self):
        older = filing([PRIOR_END, OLDEST_END], {PRIOR_END: 950.0, OLDEST_END: 800.0}, {PRIOR_END: 150.0, OLDEST_END: 140.0})
        result = extracted({2031: NEWEST, 2030: older})
        self.assertEqual(result.annual[2030]["revenue"], 900.0)
        self.assertEqual(result.field_provenance["FY2030.revenue"]["filing_year"], 2031)

    def test_an_older_filing_fills_the_third_balance_sheet_year(self):
        older = filing([PRIOR_END, OLDEST_END], {PRIOR_END: 900.0, OLDEST_END: 800.0}, {PRIOR_END: 150.0, OLDEST_END: 140.0})
        result = extracted({2031: NEWEST, 2030: older})
        self.assertEqual(result.balance[2029]["cash_and_equivalents"], 140.0)
        self.assertEqual(result.field_provenance["FY2029.cash_and_equivalents"]["filing_year"], 2030)
        self.assertEqual(result.balance[2030]["cash_and_equivalents"], 150.0)
        self.assertEqual(result.cross_filing_differences, [])

    def test_a_year_two_filings_print_differently_is_one_restatement_candidate(self):
        older = filing([PRIOR_END, OLDEST_END], {PRIOR_END: 950.0, OLDEST_END: 800.0}, {PRIOR_END: 150.0, OLDEST_END: 140.0})
        result = extracted({2031: NEWEST, 2030: older})
        (difference,) = result.cross_filing_differences
        self.assertEqual({k: difference[k] for k in ("field", "fiscal_year", "latest_value", "older_value",
                                                     "latest_filing_year", "older_filing_year")},
                         {"field": "revenue", "fiscal_year": 2030, "latest_value": 900.0, "older_value": 950.0,
                          "latest_filing_year": 2031, "older_filing_year": 2030})
        self.assertEqual(result.annual[2030]["revenue"], 900.0)

    def test_a_value_tagged_off_the_statement_gives_way_to_the_older_filings_statement(self):
        # The newest filing tags the third year's cash and assets only in other statements (an equity statement).
        instant = {"duration": False}
        notes = {"EquityStatement": [("CashAndCashEquivalentsAtCarryingValue", {OLDEST_END: 145.0}, instant),
                                     ("Assets", {OLDEST_END: 800.0}, instant),
                                     ("LiabilitiesAndStockholdersEquity", {OLDEST_END: 800.0}, instant)]}
        newest = filing([PERIOD_END, PRIOR_END, OLDEST_END], {PERIOD_END: 1000.0, PRIOR_END: 900.0, OLDEST_END: 800.0},
                        {PERIOD_END: 200.0, PRIOR_END: 150.0}, notes=notes)
        older = filing([PRIOR_END, OLDEST_END], {PRIOR_END: 900.0, OLDEST_END: 800.0}, {PRIOR_END: 150.0, OLDEST_END: 140.0})
        result = extracted({2031: newest, 2030: older})
        self.assertEqual(result.balance[2029]["cash_and_equivalents"], 140.0)
        self.assertEqual(extracted({2031: newest}).balance[2029]["cash_and_equivalents"], 145.0)

    def test_an_older_filing_fills_a_field_the_newest_leaves_a_gap_for_a_year_both_print(self):
        newest = filing([PERIOD_END, PRIOR_END, OLDEST_END], {PERIOD_END: 1000.0, OLDEST_END: 800.0},
                        {PERIOD_END: 200.0, PRIOR_END: 150.0})
        older = filing([PRIOR_END, OLDEST_END], {PRIOR_END: 900.0, OLDEST_END: 800.0}, {PRIOR_END: 150.0, OLDEST_END: 140.0})
        self.assertNotIn("revenue", extracted({2031: newest}).annual.get(2030, {}))
        result = extracted({2031: newest, 2030: older})
        self.assertEqual(result.annual[2030]["revenue"], 900.0)
        self.assertEqual(result.field_provenance["FY2030.revenue"]["filing_year"], 2030)

    def test_a_field_whose_maths_broke_in_the_newest_filing_is_not_filled_from_an_older_one(self):
        newest = filing([PERIOD_END, PRIOR_END, OLDEST_END], {PERIOD_END: 1000.0, PRIOR_END: 900.0, OLDEST_END: 800.0},
                        {PERIOD_END: 200.0, PRIOR_END: 150.0}, calcs=[("OperatingIncomeLoss", "Revenues", 1.0)])
        older = filing([PRIOR_END, OLDEST_END], {PRIOR_END: 300.0, OLDEST_END: 300.0}, {PRIOR_END: 150.0, OLDEST_END: 140.0})
        result = extracted({2031: newest, 2030: older})
        self.assertNotIn("revenue", result.annual.get(2030, {}))
        provenance = result.field_provenance["FY2030.revenue"]
        self.assertEqual((provenance["status"], provenance["filing_year"]), ("gap: maths broke", 2031))

    def test_a_filled_gap_keeps_the_newest_filings_reason(self):
        newest = filing([PERIOD_END, PRIOR_END, OLDEST_END], {PERIOD_END: 1000.0, OLDEST_END: 800.0},
                        {PERIOD_END: 200.0, PRIOR_END: 150.0})
        older = filing([PRIOR_END, OLDEST_END], {PRIOR_END: 900.0, OLDEST_END: 800.0}, {PRIOR_END: 150.0, OLDEST_END: 140.0})
        provenance = extracted({2031: newest, 2030: older}).field_provenance["FY2030.revenue"]
        self.assertEqual(provenance["filing_year"], 2030)
        self.assertEqual(provenance["replaced_gap"]["filing_year"], 2031)
        self.assertEqual(provenance["replaced_gap"]["status"], "gap: no tag")

    def test_a_field_the_newest_does_not_report_is_not_filled_from_an_older_filing(self):
        newest = filing([PERIOD_END, PRIOR_END, OLDEST_END], {PERIOD_END: 1000.0, PRIOR_END: 900.0, OLDEST_END: 800.0},
                        {PERIOD_END: 200.0, PRIOR_END: 150.0}, operating_income={PERIOD_END: 300.0, OLDEST_END: 300.0})
        older = filing([PRIOR_END, OLDEST_END], {PRIOR_END: 900.0, OLDEST_END: 800.0}, {PRIOR_END: 150.0, OLDEST_END: 140.0})
        result = extracted({2031: newest, 2030: older})
        self.assertNotIn("operating_income", result.annual[2030])
        self.assertEqual(result.field_provenance["FY2030.operating_income"]["status"], "not reported")

    def test_a_missing_older_filing_leaves_the_year_out_with_the_window_warning(self):
        result = extracted({2031: NEWEST}, target_years=[2028, 2029, 2030, 2031])
        self.assertEqual(result.years, [2029, 2030, 2031])
        self.assertIn("FY2028 excluded from the audit window (missing: revenue, operating_income, net_income, "
                      "operating_cash_flow, capital_expenditures).", result.warnings)
        self.assertNotIn(2029, result.balance)


if __name__ == "__main__":
    unittest.main()
