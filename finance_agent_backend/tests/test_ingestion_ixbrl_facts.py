"""The iXBRL fact reader (app/services/ingestion/ixbrl_facts.py): contexts, units, values and where each fact sits."""

import unittest

from app.services.ingestion.ixbrl_facts import (
    LineName, body_facts, line_names, parsed_body, read_filing_facts,
)

HEADER = """<ix:header><ix:hidden>
<ix:nonFraction name="us-gaap:CommonStockSharesOutstanding" contextRef="i1" unitRef="shares" decimals="-3" scale="3"
  format="ixt:num-dot-decimal">14,840,390</ix:nonFraction>
</ix:hidden><ix:resources>
<xbrli:context id="d1"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">1</xbrli:identifier></xbrli:entity>
  <xbrli:period><xbrli:startDate>2025-01-01</xbrli:startDate><xbrli:endDate>2025-12-31</xbrli:endDate></xbrli:period></xbrli:context>
<xbrli:context id="i1"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">1</xbrli:identifier></xbrli:entity>
  <xbrli:period><xbrli:instant>2025-12-31</xbrli:instant></xbrli:period></xbrli:context>
<xbrli:context id="d1_seg"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">1</xbrli:identifier>
  <xbrli:segment><xbrldi:explicitMember dimension="srt:ProductOrServiceAxis">us-gaap:ProductMember</xbrldi:explicitMember>
  </xbrli:segment></xbrli:entity>
  <xbrli:period><xbrli:startDate>2025-01-01</xbrli:startDate><xbrli:endDate>2025-12-31</xbrli:endDate></xbrli:period></xbrli:context>
<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
<xbrli:unit id="shares"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>
<xbrli:unit id="usdPerShare"><xbrli:divide><xbrli:unitNumerator><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unitNumerator>
  <xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unitDenominator></xbrli:divide></xbrli:unit>
</ix:resources></ix:header>"""

BODY = """<table><tr><td>Spacer</td></tr></table>
<table>
<tr><td>Total net sales</td><td>$</td><td><ix:nonFraction name="us-gaap:Revenues" contextRef="d1" unitRef="usd"
  decimals="-6" scale="6" format="ixt:num-dot-decimal" id="f1">391,035</ix:nonFraction></td></tr>
<tr><td>Products</td><td><ix:nonFraction name="us-gaap:Revenues" contextRef="d1_seg" unitRef="usd" decimals="-6"
  scale="6">294,866</ix:nonFraction></td></tr>
<tr><td>Other income (expense), net</td><td>(<ix:nonFraction name="us-gaap:NonoperatingIncomeExpense" contextRef="d1"
  unitRef="usd" decimals="-6" scale="6" sign="-" format="ixt:num-dot-decimal">269</ix:nonFraction>)</td></tr>
<tr><td>Restructuring</td><td><ix:nonFraction name="us-gaap:RestructuringCharges" contextRef="d1" unitRef="usd"
  decimals="-6" scale="6" format="ixt:fixed-zero">—</ix:nonFraction></td></tr>
<tr><td>Diluted</td><td>$<ix:nonFraction name="us-gaap:EarningsPerShareDiluted" contextRef="d1" unitRef="usdPerShare"
  decimals="2" format="ixt:num-dot-decimal">6.08</ix:nonFraction></td></tr>
<tr><td>Net income</td><td><ix:nonFraction name="us-gaap:ProfitLoss" contextRef="d1" unitRef="usd" decimals="-6"
  scale="6"><ix:nonFraction name="us-gaap:NetIncomeLoss" contextRef="d1" unitRef="usd" decimals="-6"
  scale="6">93,736</ix:nonFraction></ix:nonFraction></td></tr>
</table>
<p>The company has <ix:nonFraction name="dei:NumberOfVendors" contextRef="d1" unitRef="shares" decimals="INF"
  format="ixt-sec:numwordsen">twenty-two</ix:nonFraction> vendors and
  <ix:nonFraction name="us-gaap:Foo" contextRef="d1" unitRef="usd" format="ixt:date-month-day">March 1</ix:nonFraction>.</p>
<p><ix:nonFraction name="us-gaap:Bar" contextRef="d1" unitRef="usd" xsi:nil="true"></ix:nonFraction></p>"""

HTML = f"<html><body>{HEADER}{BODY}</body></html>"


def _by_concept(facts, concept):
    return [fact for fact in facts if fact.concept == concept]


class HeaderTests(unittest.TestCase):
    def setUp(self):
        self.filing = read_filing_facts(HTML)

    def test_contexts_hold_periods_and_dimensions(self):
        self.assertEqual((self.filing.contexts["d1"].start, self.filing.contexts["d1"].end), ("2025-01-01", "2025-12-31"))
        self.assertEqual((self.filing.contexts["i1"].start, self.filing.contexts["i1"].end), (None, "2025-12-31"))
        self.assertEqual(self.filing.contexts["d1_seg"].dimensions, {"srt:ProductOrServiceAxis": "us-gaap:ProductMember"})
        self.assertEqual(self.filing.contexts["d1"].dimensions, {})

    def test_units_include_a_per_share_ratio(self):
        self.assertEqual(self.filing.units, {"usd": "iso4217:USD", "shares": "xbrli:shares",
                                             "usdPerShare": "iso4217:USD/xbrli:shares"})

    def test_a_hidden_fact_is_read_from_the_header_and_marked(self):
        (shares,) = _by_concept(self.filing.facts, "us-gaap:CommonStockSharesOutstanding")
        self.assertTrue(shares.hidden)
        self.assertEqual(shares.value, 14_840_390_000)
        self.assertIsNone(shares.table_index)


class ValueTests(unittest.TestCase):
    def setUp(self):
        self.facts = read_filing_facts(HTML).facts

    def test_scale_applies_and_the_row_label_and_table_are_kept(self):
        total = _by_concept(self.facts, "us-gaap:Revenues")[0]
        self.assertEqual(total.value, 391_035_000_000)
        self.assertEqual((total.row_label, total.table_index, total.fact_id), ("Total net sales", 1, "f1"))
        self.assertEqual(total.decimals, -6)

    def test_sign_minus_negates_the_printed_number(self):
        (other,) = _by_concept(self.facts, "us-gaap:NonoperatingIncomeExpense")
        self.assertTrue(other.negated)
        self.assertEqual(other.value, -269_000_000)

    def test_zero_dash_and_number_words_and_per_share(self):
        self.assertEqual(_by_concept(self.facts, "us-gaap:RestructuringCharges")[0].value, 0)
        self.assertEqual(_by_concept(self.facts, "dei:NumberOfVendors")[0].value, 22)
        eps = _by_concept(self.facts, "us-gaap:EarningsPerShareDiluted")[0]
        self.assertEqual((eps.value, eps.unit_id, eps.row_label), (6.08, "usdPerShare", "Diluted"))

    def test_a_number_tagged_with_two_concepts_gives_two_facts(self):
        self.assertEqual(_by_concept(self.facts, "us-gaap:ProfitLoss")[0].value, 93_736_000_000)
        self.assertEqual(_by_concept(self.facts, "us-gaap:NetIncomeLoss")[0].value, 93_736_000_000)

    def test_an_unknown_format_is_counted_with_no_value_and_nil_is_not_unreadable(self):
        (unknown,) = _by_concept(self.facts, "us-gaap:Foo")
        self.assertTrue(unknown.unreadable)
        self.assertIsNone(unknown.value)
        (nil,) = _by_concept(self.facts, "us-gaap:Bar")
        self.assertTrue(nil.nil)
        self.assertFalse(nil.unreadable)

    def test_a_fact_in_text_has_no_table_or_row(self):
        vendors = _by_concept(self.facts, "dei:NumberOfVendors")[0]
        self.assertEqual((vendors.table_index, vendors.row_label), (None, ""))

    def test_the_dimensioned_fact_keeps_its_context(self):
        products = _by_concept(self.facts, "us-gaap:Revenues")[1]
        self.assertEqual((products.context_id, products.row_label), ("d1_seg", "Products"))


class BodyTreeTests(unittest.TestCase):
    def test_table_positions_follow_the_parsed_body_order(self):
        soup = parsed_body(HTML)
        tables = soup.find_all("table")
        fact = _by_concept(body_facts(soup), "us-gaap:Revenues")[0]
        self.assertIn("Total net sales", tables[fact.table_index].get_text())



class LineNameTests(unittest.TestCase):
    """The balance-sheet line a filing names for an amount, in tagged text it does not print."""

    TAG = ('<ix:nonNumeric contextRef="{context}" name="us-gaap:{amount}StatementOfFinancialPositionExtensible{kind}" '
           'id="x">{urls}</ix:nonNumeric>')

    def named(self, *tags):
        return line_names(HTML.replace("</ix:hidden>", "".join(self.TAG.format(**t) for t in tags) + "</ix:hidden>"))

    def test_the_amount_its_context_and_the_line_without_its_prefix(self):
        (current, rest) = self.named(
            dict(context="i1", amount="FinanceLeaseLiabilityCurrent", kind="List",
                 urls="http://fasb.org/us-gaap/2025#ShortTermBorrowings"),
            dict(context="i1", amount="FinanceLeaseLiabilityNoncurrent", kind="Enumeration",
                 urls="http://www.exco.com/20251231#DebtAndLeases"))
        self.assertEqual(current, LineName("us-gaap:FinanceLeaseLiabilityCurrent", "i1", ("ShortTermBorrowings",)))
        self.assertEqual((rest.concept, rest.lines), ("us-gaap:FinanceLeaseLiabilityNoncurrent", ("DebtAndLeases",)))

    def test_several_lines_are_kept_once_each(self):
        url = "http://fasb.org/us-gaap/2025#"
        (name,) = self.named(dict(context="i1", amount="FinanceLeaseLiability", kind="List",
                                  urls=f"{url}DebtCurrent {url}LongTermDebt {url}DebtCurrent"))
        self.assertEqual(name.lines, ("DebtCurrent", "LongTermDebt"))

    def test_a_filing_without_the_tag_or_with_an_empty_one_names_none(self):
        self.assertEqual(line_names(HTML), [])
        self.assertEqual(self.named(dict(context="i1", amount="FinanceLeaseLiability", kind="List", urls="")), [])

    def test_the_filing_reader_returns_them_and_the_facts_do_not_change(self):
        tag = self.TAG.format(context="i1", amount="FinanceLeaseLiability", kind="List", urls="http://x/y#DebtCurrent")
        filing = read_filing_facts(HTML.replace("</ix:hidden>", tag + "</ix:hidden>"))
        self.assertEqual([n.lines for n in filing.line_names], [("DebtCurrent",)])
        self.assertEqual(filing.facts, read_filing_facts(HTML).facts)


if __name__ == "__main__":
    unittest.main()
