"""A table is named by the iXBRL concepts on its numbers: which primary statement it is, if any."""

import os
import shutil
import tempfile
import unittest

from bs4 import BeautifulSoup

from app.services.ingestion.chunker import SECChunker
from app.services.ingestion.sec_parser import SECParser
from app.services.ingestion.statement_tags import StatementTag, statement_tag, table_concepts


def concepts(*names: str):
    return [f"us-gaap:{name}" for name in names]


class StatementTagTests(unittest.TestCase):
    def test_the_balance_sheet_carries_total_liabilities_and_equity_with_total_assets(self):
        tag = statement_tag(concepts("CashAndCashEquivalentsAtCarryingValue", "Assets", "LiabilitiesCurrent", "LiabilitiesAndStockholdersEquity"))

        self.assertEqual(tag.kind, "balance_sheet")
        self.assertEqual(tag.score, 3)

    def test_the_cash_flow_statement_carries_operating_cash_with_an_investing_or_financing_total(self):
        tag = statement_tag(concepts("NetIncomeLoss", "NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInInvestingActivities"))

        self.assertEqual(tag.kind, "cash_flow")

    def test_the_income_statement_carries_earnings_per_share_with_revenue_or_operating_income(self):
        for top_line in ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "OperatingIncomeLoss"):
            with self.subTest(top_line=top_line):
                tag = statement_tag(concepts(top_line, "CostOfRevenue", "NetIncomeLoss", "EarningsPerShareDiluted"))
                self.assertEqual(tag.kind, "income_statement")

    def test_notes_are_not_statements(self):
        for name, names in (
            ("EPS note: net income and EPS, no revenue", ("NetIncomeLoss", "EarningsPerShareBasic", "WeightedAverageNumberOfDilutedSharesOutstanding")),
            ("segment note: revenue and operating income, no EPS", ("Revenues", "OperatingIncomeLoss")),
            ("pro forma note", ("BusinessAcquisitionsProFormaRevenue", "BusinessAcquisitionsProFormaNetIncomeLoss")),
            ("equity statement", ("StockholdersEquity", "NetIncomeLoss", "PaymentsOfDividends")),
            ("cash flow summary with operating cash only", ("NetCashProvidedByUsedInOperatingActivities",)),
        ):
            with self.subTest(name):
                self.assertEqual(statement_tag(concepts(*names)).kind, "none")

    def test_a_table_carrying_cash_flow_markers_is_not_also_an_income_statement(self):
        tag = statement_tag(concepts("Revenues", "EarningsPerShareDiluted", "NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInFinancingActivities"))

        self.assertEqual(tag.kind, "cash_flow")

    def test_an_untagged_table_is_none(self):
        self.assertEqual(statement_tag([]), StatementTag("none", 0))

    def test_continuing_operations_variants_count(self):
        tag = statement_tag(concepts("NetCashProvidedByUsedInOperatingActivitiesContinuingOperations", "NetCashProvidedByUsedInFinancingActivitiesContinuingOperations"))

        self.assertEqual(tag.kind, "cash_flow")


class TableConceptsTests(unittest.TestCase):
    def test_the_concepts_of_the_tagged_numbers_in_the_table(self):
        table = BeautifulSoup(
            '<table><tr><td>Total assets</td><td><ix:nonFraction name="us-gaap:Assets" contextRef="c1">100</ix:nonFraction></td></tr>'
            '<tr><td>Total</td><td><ix:nonfraction name="us-gaap:LiabilitiesAndStockholdersEquity">100</ix:nonfraction></td></tr></table>',
            "html.parser",
        ).find("table")

        self.assertEqual(table_concepts(table), ["us-gaap:Assets", "us-gaap:LiabilitiesAndStockholdersEquity"])


HEADER = (
    '<ix:header><ix:hidden><ix:nonNumeric name="dei:DocumentType">10-K</ix:nonNumeric>'
    '<ix:nonNumeric name="dei:TradingSymbol">EXCO</ix:nonNumeric>'
    '<ix:nonNumeric name="dei:EntityRegistrantName">Example Holdings, Inc.</ix:nonNumeric>'
    '<ix:nonNumeric name="dei:DocumentPeriodEndDate">December 31, 2031</ix:nonNumeric></ix:hidden></ix:header>'
)


def fact(name: str, value: str) -> str:
    return f'<ix:nonFraction name="us-gaap:{name}">{value}</ix:nonFraction>'


def table(*rows) -> str:
    """A tagged table: each row is (label, concept, value); a row with concept None is a header or text row."""
    body = "".join(f"<tr><td>{label}</td><td>{fact(concept, value) if concept else value}</td></tr>" for label, concept, value in rows)
    return f"<table>{body}</table>"


BALANCE = table(("", None, "2031"), ("Total assets", "Assets", "900"), ("Total liabilities and equity", "LiabilitiesAndStockholdersEquity", "900"))
NOTE = table(("", None, "2031"), ("Operating lease liabilities", "OperatingLeaseLiability", "40"))
CASH_OPERATING_INVESTING = table(("", None, "2031"), ("Net cash from operating activities", "NetCashProvidedByUsedInOperatingActivities", "500"),
                                 ("Net cash used in investing activities", "NetCashProvidedByUsedInInvestingActivities", "(200)"))
CASH_FINANCING = table(("", None, "2031"), ("Net cash used in financing activities", "NetCashProvidedByUsedInFinancingActivities", "(250)"),
                       ("Increase in cash", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect", "50"))
PAGE_FOOTER = "<table><tr><td>2031 Annual Report</td><td>47</td></tr></table>"
ASSETS_PAGE = table(("", None, "2031"), ("Total current assets", "AssetsCurrent", "400"), ("Total assets", "Assets", "900"))
LIABILITIES_PAGE = table(("", None, "2031"), ("Total liabilities", "Liabilities", "600"), ("Total liabilities and equity", "LiabilitiesAndStockholdersEquity", "900"))


class StoredTagTests(unittest.TestCase):
    def tables(self, *body: str):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "exco-20311231.htm")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"<html><body>{HEADER}<div>Item 8. Financial Statements and Supplementary Data</div>{''.join(body)}</body></html>")
        metadata, sections = SECParser().parse(path)
        return [c for c in SECChunker().chunk_document(metadata, sections) if c.chunk_type == "table"]

    def test_each_table_chunk_records_the_statement_it_is(self):
        tables = self.tables(BALANCE, NOTE)

        self.assertEqual([(t.metadata["statement"], t.metadata["statement_score"]) for t in tables], [("balance_sheet", 2), ("none", 0)])

    def test_a_statement_split_by_a_page_footer_table_is_stored_as_one_chunk(self):
        tables = self.tables(CASH_OPERATING_INVESTING, PAGE_FOOTER, CASH_FINANCING)

        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0].metadata["statement"], "cash_flow")
        for printed in ("500", "(200)", "(250)", "50"):
            self.assertIn(printed, tables[0].content)
        self.assertNotIn("Annual Report", tables[0].content)

    def test_a_statement_split_with_nothing_between_is_stored_as_one_chunk(self):
        tables = self.tables(CASH_OPERATING_INVESTING, CASH_FINANCING)

        self.assertEqual([t.metadata["statement"] for t in tables], ["cash_flow"])

    def test_a_balance_sheet_printed_as_an_assets_page_and_a_liabilities_page_is_joined(self):
        tables = self.tables(ASSETS_PAGE, LIABILITIES_PAGE)

        self.assertEqual([t.metadata["statement"] for t in tables], ["balance_sheet"])

    def test_a_note_after_a_statement_stays_its_own_chunk(self):
        tables = self.tables(BALANCE, NOTE)

        self.assertEqual(len(tables), 2)

    def test_a_page_footer_table_before_a_complete_statement_stays_apart(self):
        footer = "<table><tr><td>Example Holdings</td><td>2031 Form 10-K</td><td>52</td></tr></table>"
        tables = self.tables(footer, BALANCE)

        self.assertEqual([t.metadata["statement"] for t in tables], ["none", "balance_sheet"])
        self.assertNotIn("Form 10-K", tables[1].content)

    def test_a_statement_never_joins_a_non_statement_table_before_it(self):
        equity = table(("", None, "2031"), ("Dividends", "PaymentsOfDividends", "(40)"), ("Total equity", "StockholdersEquity", "300"))
        tables = self.tables(equity, CASH_OPERATING_INVESTING, CASH_FINANCING)

        self.assertEqual([t.metadata["statement"] for t in tables], ["none", "cash_flow"])

    def test_tables_with_a_paragraph_between_are_not_joined(self):
        paragraph = "<div>" + "The following discussion explains the changes in cash flows during the year in detail. " * 3 + "</div>"
        tables = self.tables(CASH_OPERATING_INVESTING, paragraph, CASH_FINANCING)

        self.assertEqual(len(tables), 2)


if __name__ == "__main__":
    unittest.main()
