"""Choice options for a picked field: our pick, the rejected candidates, the neighbouring printed rows, "none"."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.definitions import FIELD_DEFINITIONS
from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from app.agents.specialized.financial_auditor.context.tagged.options import build_options
from app.agents.specialized.financial_auditor.context.tagged.resolve import FieldResult, Status, resolve_filing
from app.agents.specialized.financial_auditor.context.tagged.roles import Candidate, Source
from tests.financial_auditor.context.tagged.trees import PERIOD_END, M, make_tree

IS, BS = "income_statement", "balance_sheet"
CURRENT = {"parent": "AssetsCurrentAbstract"}


def options_for(tree, field, results=None):
    results = results or resolve_filing(tree, (PERIOD_END,))
    return build_options(tree, results).get((field, PERIOD_END))


def values(field_options):
    return [None if o.is_none else o.value / M for o in field_options.options]


def balance_sheet(extra_current=()):
    rows = [("AssetsCurrentAbstract", None),
            ("CashAndCashEquivalentsAtCarryingValue", 50, {**CURRENT, "row_label": "Cash and cash equivalents"}),
            ("AccountsReceivableNetCurrent", 30, {**CURRENT, "row_label": "Accounts receivable, net"}),
            *extra_current,
            ("AssetsCurrent", 80 + sum(r[1] for r in extra_current), {**CURRENT, "row_label": "Total current assets"}),
            ("PropertyPlantAndEquipmentNet", 120, {"row_label": "Property, net"}),
            ("Assets", 200 + sum(r[1] for r in extra_current), {"row_label": "Total assets"})]
    return make_tree({BS: rows})


class BuildOptionsTests(unittest.TestCase):
    def test_our_pick_and_the_rows_below_it_in_statement_order_then_none(self):
        tree = make_tree({IS: [("Revenues", 1000), ("CostOfRevenue", 600), ("GrossProfit", 400),
                               ("OperatingExpenses", 150), ("OperatingIncomeLoss", 250)]})
        fo = options_for(tree, "revenue")
        self.assertEqual(values(fo), [1000, 600, 400, None])
        self.assertEqual([o.id for o in fo.options], ["a", "b", "c", "d"])
        self.assertEqual(fo.ours_id, "a")
        self.assertTrue(fo.options[0].is_ours and fo.options[-1].is_none)

    def test_neighbours_stop_at_the_parent_boundary(self):
        fo = options_for(balance_sheet(), "accounts_receivable")
        self.assertEqual(values(fo), [50, 30, 80, None])
        self.assertNotIn(120, values(fo))

    def test_rows_with_equal_values_merge_and_keep_every_label(self):
        tree = balance_sheet(extra_current=(("OtherAssetsCurrent", 30, {**CURRENT, "row_label": "Other current"}),))
        fo = options_for(tree, "accounts_receivable")
        ours = [o for o in fo.options if o.is_ours]
        self.assertEqual(len(ours), 1)
        self.assertEqual(sorted(ours[0].labels), ["Accounts receivable, net", "Other current"])
        self.assertEqual(values(fo).count(30), 1)

    def test_a_pick_with_no_alternative_gets_ours_and_none(self):
        fo = options_for(make_tree({IS: [("Revenues", 1000)]}), "revenue")
        self.assertEqual(values(fo), [1000, None])
        self.assertEqual(fo.ours_id, "a")

    def test_rejected_candidates_are_options(self):
        tree = make_tree({IS: [("Revenues", 1000), ("SalesRevenueNet", 990), ("CostOfRevenue", 600),
                               ("GrossProfit", 400)]})
        fo = options_for(tree, "revenue")
        self.assertIn(990, values(fo))
        self.assertEqual(fo.options[[o.id for o in fo.options].index(fo.ours_id)].value, 1000 * M)

    def test_gaps_and_not_reported_fields_get_no_options(self):
        tree = make_tree({IS: [("Revenues", 1000), ("InterestExpense", 20), ("InterestExpenseNonoperating", 25)]})
        results = resolve_filing(tree, (PERIOD_END,))
        self.assertEqual(results[("interest_expense", PERIOD_END)].status, Status.GAP_AMBIGUOUS)
        built = build_options(tree, results)
        self.assertNotIn(("interest_expense", PERIOD_END), built)
        self.assertTrue(all(results[key].status is Status.PICKED for key in built))

    def test_a_summed_pick_is_labelled_by_its_reason_and_gets_its_first_line_neighbours(self):
        tree = balance_sheet()
        ar_fact = tree.statement_role(BS).line("AccountsReceivableNetCurrent").values[PERIOD_END]
        summed = Candidate("short_term_debt", 30 * M, -6, (ar_fact,), Source.SUM, reason="current debt + paper")
        results = {("short_term_debt", PERIOD_END): FieldResult("short_term_debt", PERIOD_END, 30 * M, Status.PICKED,
                                                                chosen=summed)}
        fo = build_options(tree, results)[("short_term_debt", PERIOD_END)]
        ours = next(o for o in fo.options if o.is_ours)
        self.assertEqual(ours.labels, ("current debt + paper",))
        self.assertEqual(values(fo), [50, 30, 80, None])

    def test_ids_are_stable_for_the_same_input(self):
        tree = balance_sheet()
        self.assertEqual(options_for(tree, "accounts_receivable"), options_for(tree, "accounts_receivable"))


class FieldDefinitionsTests(unittest.TestCase):
    def test_every_field_has_a_definition(self):
        self.assertEqual(set(FIELD_DEFINITIONS), set(FIELD_ROLES))
        self.assertTrue(all(text.strip() for text in FIELD_DEFINITIONS.values()))


if __name__ == "__main__":
    unittest.main()
