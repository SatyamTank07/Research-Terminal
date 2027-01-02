"""Segment and revenue-line facts: one naming rule for every filer, the filer's own profit measure, its own table."""

import unittest

from app.agents.specialized.business_strategist import RevenueLineFigure, SegmentFigure
from app.agents.specialized.business_strategist.facts import REVENUE_LINE_SOURCE, SEGMENT_SOURCE, strategy_facts
from tests.lead_synthesizer.report_fixtures import mock_moat


def _segment(name="Cloud", year=2025, revenue=200.0, **fields) -> SegmentFigure:
    return SegmentFigure(segment_name=name, fiscal_year=year, revenue=revenue, source_chunk_id="seg-note", **fields)


def _line(name, year=2025, revenue=50.0, **fields) -> RevenueLineFigure:
    return RevenueLineFigure(name=name, fiscal_year=year, revenue=revenue, source_chunk_id="rev-note", **fields)


def _facts(segments=(), lines=()):
    return strategy_facts(mock_moat().model_copy(update={"segment_financials": list(segments),
                                                         "revenue_lines": list(lines)}))


def _ids(facts):
    return [fact.id for fact in facts]


class TestSegmentFacts(unittest.TestCase):
    def test_a_segment_offers_revenue_profit_shares_and_changes(self):
        facts = _facts([
            _segment(revenue_share_pct=40.0, revenue_growth_pct=25.0, segment_profit=60.0, profit_margin_pct=30.0,
                     profit_share_pct=55.0, profit_measure="Operating income"),
            _segment(year=2024, revenue=160.0, segment_profit=40.0, profit_margin_pct=25.0),
        ])
        values = {fact.id: (fact.value, fact.unit) for fact in facts}
        self.assertEqual(values["segment_cloud_revenue_FY2025"], (200.0, "usd_m"))
        self.assertEqual(values["segment_cloud_revenue_share_FY2025"], (40.0, "pct"))
        self.assertEqual(values["segment_cloud_revenue_change_FY2025"], (25.0, "pct"))
        self.assertEqual(values["segment_cloud_profit_share_FY2025"], (55.0, "pct"))
        self.assertEqual(values["segment_cloud_profit_change_FY2025"], (50.0, "pct"))
        self.assertEqual(values["segment_cloud_margin_change_FY2025"], (500.0, "bps"))

    def test_the_label_names_the_filers_own_profit_measure(self):
        for measure, words in (("Gross profit", "gross profit"), ("Operating income", "operating income"),
                               (None, "segment profit")):
            facts = _facts([_segment(segment_profit=60.0, profit_margin_pct=30.0, profit_measure=measure)])
            self.assertEqual(facts.get("segment_cloud_profit_FY2025").label, f"Cloud segment {words}, FY2025")
            self.assertIn(f"({words} / segment revenue)", facts.get("segment_cloud_margin_FY2025").label)

    def test_a_missing_value_gives_no_fact(self):
        self.assertEqual(_ids(_facts([_segment()])), ["segment_cloud_revenue_FY2025"])

    def test_an_unallocated_line_states_its_cost_but_not_a_placeholder_revenue(self):
        facts = _facts([_segment("Corporate", revenue=0.0, revenue_share_pct=0.0, segment_profit=-30.0, reportable=False)])
        self.assertEqual(_ids(facts), ["segment_corporate_profit_FY2025"])
        self.assertIn("not a reportable segment", facts.get("segment_corporate_profit_FY2025").label)

    def test_a_table_that_labels_its_newest_year_differently_offers_nothing(self):
        """A retailer's "fiscal 2024" can be the year our audit calls FY2025: no figure beats one for the wrong year."""
        facts = _facts([_segment(year=2024), _segment(year=2023)], [_line("Ads"), _line("Ads", year=2024)])
        self.assertEqual({fact.id.split("_FY")[0] for fact in facts}, {"revenue_line_ads_revenue"})

    def test_every_reported_figure_cites_its_own_table(self):
        facts = _facts([_segment(revenue_growth_pct=5.0)], [_line("Ads")])
        self.assertEqual(facts.get("segment_cloud_revenue_FY2025").source, ("chunks", ("seg-note",), SEGMENT_SOURCE))
        self.assertEqual(facts.get("revenue_line_ads_revenue_FY2025").source,
                         ("chunks", ("rev-note",), REVENUE_LINE_SOURCE))


class TestNames(unittest.TestCase):
    def test_ids_come_from_any_printed_name_by_one_rule(self):
        for name, part in (("Compute & Networking", "compute_and_networking"),
                           ("Wearables, Home and Accessories", "wearables_home_and_accessories"),
                           ("Nestlé Café – U.S.", "nestle_cafe_u_s"), ("日本", "unnamed")):
            self.assertEqual(_ids(_facts([_segment(name)])), [f"segment_{part}_revenue_FY2025"])

    def test_a_segment_and_a_revenue_line_with_one_name_stay_apart(self):
        self.assertEqual(_ids(_facts([_segment("AWS")], [_line("AWS")])),
                         ["segment_aws_revenue_FY2025", "revenue_line_aws_revenue_FY2025"])

    def test_lines_that_repeat_a_name_take_their_parents_name(self):
        facts = _facts(lines=[_line("Other", parent="Hardware", revenue=1.0), _line("Other", parent="Software", revenue=2.0),
                              _line("Other", parent="Hardware", revenue=3.0, year=2024)])
        self.assertEqual({fact.id: fact.value for fact in facts if fact.unit == "usd_m"}, {
            "revenue_line_hardware_other_revenue_FY2025": 1.0,
            "revenue_line_software_other_revenue_FY2025": 2.0,
            "revenue_line_hardware_other_revenue_FY2024": 3.0,
        })
        self.assertIn("(part of Software)", facts.get("revenue_line_software_other_revenue_FY2025").label)

    def test_names_that_shorten_to_one_id_are_numbered(self):
        long = "Products and services sold through independent distributors in "
        self.assertEqual(_ids(_facts([_segment(long + "Asia"), _segment(long + "Europe")])),
                         ["segment_products_and_services_sold_through_independent_revenue_FY2025",
                          "segment_products_and_services_sold_through_independent_2_revenue_FY2025"])


if __name__ == "__main__":
    unittest.main()
