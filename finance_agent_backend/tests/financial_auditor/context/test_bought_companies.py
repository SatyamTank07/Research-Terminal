"""The receivables and inventory of companies bought in a year, as the filing tags them."""

import unittest

from app.agents.specialized.financial_auditor.context.bought_companies import TAGS, add_bought, read_bought
from app.services.statement_tree import FilingTree, TreeFact

RECEIVABLES, INVENTORY = TAGS["bought_receivables"], TAGS["bought_inventories"]


def _fact(millions, day, company="x:AlphaMember", concept=RECEIVABLES, hidden=False, **axes):
    dimensions = {**({"us-gaap:BusinessAcquisitionAxis": company} if company else {}), **axes}
    return TreeFact(concept, millions * 1e6, None, day, dimensions, "iso4217:USD", -6, hidden, "", None, "", "")


def _read(*facts, ends=("2025-12-31", "2024-12-31", "2023-12-31"), year=2025):
    by_concept = {}
    for fact in facts:
        by_concept.setdefault(fact.concept, []).append(fact)
    return read_bought(FilingTree(ends[0], ends, {}, {}, None, {}, by_concept), year)


class TestReadBought(unittest.TestCase):
    def test_purchases_add_up_in_the_year_they_were_made(self):
        found = _read(_fact(202, "2025-06-02"), _fact(912, "2025-10-09", "x:BetaMember"), _fact(50, "2024-03-01", "x:OldMember"),
                      _fact(106, "2025-06-02", concept=INVENTORY))
        self.assertEqual(found, {2025: {"bought_receivables": 1114.0, "bought_inventories": 106.0}, 2024: {"bought_receivables": 50.0}})

    def test_an_amount_dated_at_a_year_end_is_no_proof_of_a_purchase(self):
        self.assertEqual(_read(_fact(100, "2025-12-31"), _fact(70, "2024-12-31", "x:BetaMember")), {})
        # a 52/53-week year: the notes write the month end, a few days beside the real year end
        ends = ("2025-12-28", "2024-12-29")
        self.assertEqual(_read(_fact(100, "2024-12-31"), ends=ends), {})
        self.assertEqual(_read(_fact(100, "2025-01-02"), ends=ends), {2025: {"bought_receivables": 100.0}})

    def test_one_purchase_is_counted_once(self):
        for facts in (
            [_fact(1200, "2025-10-01"), _fact(1200, "2025-10-01", "x:SameDealMember")],  # two names for one deal
            [_fact(1200, "2025-10-01"), _fact(1150, "2025-11-15")],  # restated later: the amount of the purchase date
            [_fact(700, "2025-10-01"), _fact(500, "2025-10-01", "x:BetaMember"), _fact(1200, "2025-10-01", "x:AllMember")],
            [_fact(700, "2025-03-01"), _fact(500, "2025-10-01", "x:BetaMember"), _fact(1200, "2025-11-01", "x:AllMember")],
        ):
            self.assertEqual(_read(*facts), {2025: {"bought_receivables": 1200.0}})

    def test_what_is_not_the_whole_amount_of_a_purchase_is_left_out(self):
        for fact in (_fact(90, "2025-06-02", hidden=True), _fact(-5, "2025-06-02"),
                     _fact(90, "2025-06-02", **{"srt:RestatementAxis": "srt:RevisionMember"}),
                     _fact(90, "2025-06-02", concept="x:ReceivablesBought")):
            self.assertEqual(_read(fact), {})
        self.assertEqual(_read(_fact(90, "2025-06-02", company=None)), {2025: {"bought_receivables": 90.0}})

    def test_nothing_is_read_without_tags_or_without_the_year_before(self):
        self.assertEqual(read_bought(None, 2025), {})
        self.assertEqual(_read(_fact(90, "2025-06-02"), ends=("2025-12-31",)), {})

    def test_the_amounts_stand_beside_the_lines_of_their_year(self):
        inputs = {"annual_financials": [{"fiscal_year": 2024}, {"fiscal_year": 2025}]}
        add_bought(inputs, {2025: {"bought_receivables": 9.0}, 2023: {"bought_receivables": 1.0}})
        self.assertEqual(inputs["annual_financials"], [{"fiscal_year": 2024}, {"fiscal_year": 2025, "bought_receivables": 9.0}])


if __name__ == "__main__":
    unittest.main()
