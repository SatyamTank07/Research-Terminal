"""The grounding scorer on small made-up reports: which figures count as printed, which sentences rest on nothing, and
how the counts of several reports add up."""

import unittest

from app.agents.pipeline.grounding import EvidenceCounts, RunGrounding
from app.agents.shared.prose_counts import ProseCounts
from evals.grounding.checks import figure_citations, figure_texts, printed_in, unchecked_sentences
from evals.grounding.reports import StoredReport
from evals.grounding.score import GroundingScore, QuoteGrades, describe, describe_grades, score, to_baseline, worse_than
from tests.lead_synthesizer.report_fixtures import mock_audit, mock_moat, mock_risk


def report(prose=None, grounding=None, **outputs) -> StoredReport:
    return StoredReport("ACME", "Acme", 2025, outputs, prose or {}, (), grounding or RunGrounding())


def audit_read_from(**rows):
    """The fixture audit whose named FY2025 fields were each read from the given row labels of table `t1`."""
    audit = mock_audit()
    audit.data_quality.field_provenance = {
        f"FY2025.{name}": {"statement": "income_statement", "chunk_id": "t1", "status": "picked", "labels": labels}
        for name, labels in rows.items()}
    return audit


class TestPrintedFigures(unittest.TestCase):
    def test_a_table_may_print_millions_thousands_or_units(self):
        for text in ("| Net sales | 416,161 |", "| Net sales | 416,161,000 |", "| Net sales | $416,161,000,000 |"):
            self.assertTrue(printed_in(416_161.0, text), text)
        self.assertTrue(printed_in(-250.4, "| Other | (250.4) |"))
        self.assertTrue(printed_in(4_500.0, "a $4.5 billion charge"))
        self.assertFalse(printed_in(416_161.0, "| Net sales | 391,035 |"))

    def test_a_near_number_or_another_row_does_not_count(self):
        self.assertFalse(printed_in(12.3, "See Note 12"))
        table = "| Net sales | 500 |\n| Cost of  sales | 300 |"
        self.assertTrue(printed_in(300.0, table, "Cost of sales"))
        self.assertFalse(printed_in(500.0, table, "Cost of sales"))

    def test_only_a_figure_read_from_one_row_is_checked_against_its_table(self):
        audit = audit_read_from(revenue=["Net sales"], operating_income=["Products", "Services"])
        prose = {"a": "Revenue was {revenue_FY2025}, operating income {operating_income_FY2025}, margin "
                      "{operating_margin_FY2025}. Again {revenue_FY2025}."}
        revenue = next(y for y in audit.multi_year_history if y.fiscal_year == 2025).revenue
        found = figure_citations(report(prose, financial_audit=audit), lambda chunk_id: f"| Net sales | {revenue:,.0f} |")
        self.assertEqual([(f.fact_id, f.printed) for f in found], [("revenue_FY2025", True)])
        gone = figure_citations(report(prose, financial_audit=audit), lambda chunk_id: "")
        self.assertEqual([f.printed for f in gone], [False])


class TestTexts(unittest.TestCase):
    def test_a_sentence_without_a_slot_or_a_matching_quote_is_unchecked(self):
        risk = mock_risk()
        quote = risk.identified_risks[0].evidence[0].quote
        prose = {"a": "- Revenue was {revenue_FY2025}. The moat is wide.", "b": f'The filing says "{quote}". It says "we lead".'}
        bare, total = unchecked_sentences(report(prose, financial_audit=mock_audit(), risk_audit=risk))
        self.assertEqual((bare, total), ([("a", "The moat is wide."), ("b", 'It says "we lead".')], 4))

    def test_the_older_check_reads_three_kinds_of_text_only(self):
        moat = mock_moat().model_copy(update={"business_summary": "Runs 1,759 stores.", "customer_concentration":
                                              "One customer is 12% of sales.", "pricing_power_assessment": "Strong.",
                                              "moat_rationale": "Brand.", "revenue_architecture": "Sales."})
        moat.competitive_threats.clear()
        texts = figure_texts(report(business_moat=moat))
        self.assertEqual([(t.where, t.checked) for t in texts], [("customer concentration", True), ("business summary", False)])
        risk_texts = figure_texts(report(risk_audit=mock_risk()))
        self.assertTrue(all(t.checked == t.where.endswith("exposure") for t in risk_texts))


class TestTotals(unittest.TestCase):
    def _two(self) -> GroundingScore:
        first = RunGrounding(
            evidence={"strategist": EvidenceCounts(claims=8, claims_dropped=5, quotes_verified=3, quotes_not_in_filing=1,
                                                   quotes_off_topic=4)},
            prose={"auditor": ProseCounts(sentences=10, known_figures=3, invented_figures=1, unknown_slots=1, lost=2)},
            citations=9, dead_citations=0)
        second = RunGrounding(
            evidence={"strategist": EvidenceCounts(claims=2, quotes_verified=2)},
            prose={"auditor": ProseCounts(sentences=10)}, citations=4, dead_citations=1)
        return score([report(grounding=first), report(grounding=second)], lambda chunk_id: "")

    def test_only_made_up_things_are_in_the_invented_total(self):
        s = self._two()
        self.assertEqual((s.invented, s.written, s.off_topic), (3, 30, 4))
        self.assertEqual((s.prose["auditor"].removed, s.prose["auditor"].lost), (5, 2))

    def test_a_dead_citation_fails_and_an_agent_that_never_ran_is_not_shown_as_zero(self):
        text = "\n".join(describe(self._two()))
        self.assertIn("dead citations       1 of 13  FAIL", text)
        self.assertRegex(text, r"risk\s+not counted")

    def test_a_report_without_citations_never_passes(self):
        s = score([report()], lambda chunk_id: "")
        self.assertIn("FAIL (needs 0); no citations built for ACME", "\n".join(describe(s)))

    def test_unclear_quotes_count_against_the_mark_and_an_unfinished_sheet_has_no_score(self):
        self.assertIn("PASS", describe_grades(QuoteGrades(supports=95, fails=5)))
        self.assertIn("FAIL", describe_grades(QuoteGrades(supports=94, unclear=6)))
        self.assertEqual(describe_grades(QuoteGrades(supports=9, waiting=1)), "1 quote(s) still to grade")

    def test_only_rates_that_rose_are_worse(self):
        now = to_baseline(self._two(), QuoteGrades())
        before = to_baseline(self._two(), QuoteGrades())
        self.assertEqual(worse_than(now, before), [])
        before["invented"]["count"] = 1
        self.assertEqual(worse_than(now, before), ["invented: 3.3% -> 10.0%"])

    def test_worse_quotes_or_citations_are_reported_and_a_half_graded_sheet_is_not_compared(self):
        before = to_baseline(self._two(), QuoteGrades(supports=9, fails=1))
        now = to_baseline(self._two(), QuoteGrades(supports=5, unclear=5))
        now["citations"]["dead"] = 13
        self.assertEqual(worse_than(now, before), ["dead citations: 7.7% -> 100.0%",
                                                   "quotes that do not support their claim: 10.0% -> 50.0%"])
        self.assertEqual(len(worse_than({**now, "ungraded": 2}, before)), 1)


if __name__ == "__main__":
    unittest.main()
