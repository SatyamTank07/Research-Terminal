"""The statement tree: one filing's tagged facts laid out by its own presentation and calculation links."""

import unittest

from app.services.statement_tree import StatementChunk, TreeArc, TreeFact, build_tree, read_footnotes, read_named_lines

PERIOD_END = "2031-12-31"
YEAR = ("2031-01-01", "2031-12-31")
PRIOR = ("2030-01-01", "2030-12-31")
OLDEST = ("2029-01-01", "2029-12-31")
QUARTER = ("2031-10-01", "2031-12-31")

IS_ROLE = "http://exco.com/role/ConsolidatedStatementsOfIncome"
IS_CALC_ROLE = "http://exco.com/role/IncomeStatementCalculation"
BS_ROLE = "http://exco.com/role/ConsolidatedBalanceSheets"
BS_PAREN_ROLE = "http://exco.com/role/ConsolidatedBalanceSheetsParenthetical"
NOTE_ROLE = "http://exco.com/role/DebtDetails"


def fact(concept, value, period=YEAR, *, decimals=-6, dimensions=None, chunk_id="is", hidden=False, unit="iso4217:USD",
         row_label=""):
    start, end = period if isinstance(period, tuple) else (None, period)
    return TreeFact(concept=f"us-gaap:{concept}", value=value, period_start=start, period_end=end,
                    dimensions=dimensions or {}, unit=unit, decimals=decimals, hidden=hidden, text=str(value),
                    chunk_id=chunk_id, row_label=row_label, fact_id="")


def pres(role, parent, child, order, preferred_label=None):
    return TreeArc("presentation", role, f"us-gaap:{parent}", f"us-gaap:{child}", order, None, preferred_label)


def calc(role, parent, child, weight, order=1.0):
    return TreeArc("calculation", role, f"us-gaap:{parent}", f"us-gaap:{child}", order, weight, None)


INCOME_ARCS = [
    pres(IS_ROLE, "IncomeStatementAbstract", "Revenues", 1),
    pres(IS_ROLE, "IncomeStatementAbstract", "CostOfRevenue", 2),
    pres(IS_ROLE, "IncomeStatementAbstract", "OperatingExpensesAbstract", 3),
    pres(IS_ROLE, "OperatingExpensesAbstract", "SellingGeneralAndAdministrativeExpense", 1),
    pres(IS_ROLE, "IncomeStatementAbstract", "OperatingIncomeLoss", 4),
    calc(IS_CALC_ROLE, "OperatingIncomeLoss", "Revenues", 1.0),
    calc(IS_CALC_ROLE, "OperatingIncomeLoss", "CostOfRevenue", -1.0),
    calc(IS_CALC_ROLE, "OperatingIncomeLoss", "SellingGeneralAndAdministrativeExpense", -1.0),
]
INCOME_FACTS = [
    fact("Revenues", 1000e6), fact("Revenues", 900e6, PRIOR), fact("Revenues", 800e6, OLDEST),
    fact("Revenues", 260e6, QUARTER),
    fact("CostOfRevenue", 600e6), fact("SellingGeneralAndAdministrativeExpense", 100e6),
    fact("OperatingIncomeLoss", 300e6),
]
INCOME_CHUNK = StatementChunk("is", "income_statement", "| Revenues | 1,000 |", 9)


def tree(facts=INCOME_FACTS, arcs=INCOME_ARCS, chunks=(INCOME_CHUNK,)):
    return build_tree(list(facts), list(arcs), list(chunks), PERIOD_END)


class LayoutTests(unittest.TestCase):
    def test_lines_follow_the_presentation_order_with_their_depth(self):
        role = tree().statement_role("income_statement")
        self.assertEqual([(line.local, line.depth) for line in role.lines], [
            ("IncomeStatementAbstract", 0), ("Revenues", 1), ("CostOfRevenue", 1), ("OperatingExpensesAbstract", 1),
            ("SellingGeneralAndAdministrativeExpense", 2), ("OperatingIncomeLoss", 1),
        ])
        self.assertEqual([c.local for c in role.line("OperatingExpensesAbstract").children],
                         ["SellingGeneralAndAdministrativeExpense"])

    def test_calculation_children_carry_their_weights_from_the_overlapping_calculation_role(self):
        role = tree().statement_role("income_statement")
        self.assertTrue(role.has_calculation)
        self.assertEqual(role.line("OperatingIncomeLoss").calculation, (
            (1.0, "us-gaap:Revenues"), (-1.0, "us-gaap:CostOfRevenue"),
            (-1.0, "us-gaap:SellingGeneralAndAdministrativeExpense"),
        ))

    def test_a_role_without_calculation_links_says_so(self):
        arcs = [a for a in INCOME_ARCS if a.kind == "presentation"]
        role = tree(arcs=arcs).statement_role("income_statement")
        self.assertFalse(role.has_calculation)
        self.assertEqual(role.line("OperatingIncomeLoss").calculation, ())

    def test_the_preferred_label_is_kept_on_the_line(self):
        arcs = INCOME_ARCS[:1] + [pres(IS_ROLE, "IncomeStatementAbstract", "CostOfRevenue", 2,
                                       "http://www.xbrl.org/2009/role/negatedLabel")]
        self.assertTrue(tree(arcs=arcs).statement_role("income_statement").line("CostOfRevenue").negated_label)


class StatementRoleTests(unittest.TestCase):
    def test_the_statement_role_is_the_role_covering_most_of_its_chunk_concepts(self):
        other = [pres("http://exco.com/role/SegmentDetails", "SegmentAbstract", "Revenues", 1)]
        self.assertEqual(tree(arcs=INCOME_ARCS + other).statement_roles["income_statement"], IS_ROLE)

    def test_a_statement_without_a_chunk_is_absent(self):
        built = tree()
        self.assertNotIn("balance_sheet", built.statement_roles)
        self.assertIsNone(built.statement_role("balance_sheet"))

    def test_a_chunk_whose_concepts_match_no_role_gives_no_statement(self):
        facts = [fact("Assets", 5e6, PERIOD_END, chunk_id="bs")]
        built = tree(facts=INCOME_FACTS + facts, chunks=(INCOME_CHUNK, StatementChunk("bs", "balance_sheet", "", 5)))
        self.assertNotIn("balance_sheet", built.statement_roles)

    def test_the_balance_sheet_parenthetical_role_holds_the_chunk_share_counts(self):
        arcs = [
            pres(BS_ROLE, "BalanceSheetAbstract", "Assets", 1),
            pres(BS_ROLE, "BalanceSheetAbstract", "StockholdersEquity", 2),
            pres(BS_PAREN_ROLE, "ParentheticalAbstract", "CommonStockSharesOutstanding", 1),
            pres(BS_PAREN_ROLE, "ParentheticalAbstract", "CommonStockSharesIssued", 2),
        ]
        facts = [fact("Assets", 5e6, PERIOD_END, chunk_id="bs"), fact("StockholdersEquity", 2e6, PERIOD_END, chunk_id="bs"),
                 fact("CommonStockSharesOutstanding", 9e6, PERIOD_END, chunk_id="bs", unit="xbrli:shares"),
                 fact("CommonStockSharesIssued", 10e6, PERIOD_END, chunk_id="bs", unit="xbrli:shares")]
        built = build_tree(facts, arcs, [StatementChunk("bs", "balance_sheet", "", 5)], PERIOD_END)
        self.assertEqual(built.statement_roles["balance_sheet"], BS_ROLE)
        self.assertEqual(built.parenthetical_role.uri, BS_PAREN_ROLE)

    def test_note_roles_are_kept_by_uri(self):
        arcs = INCOME_ARCS + [pres(NOTE_ROLE, "DebtAbstract", "LongTermDebt", 1)]
        self.assertIn(NOTE_ROLE, tree(arcs=arcs).roles)

    def test_statement_tables_carry_the_chunks_markdown_best_score_first(self):
        weaker = StatementChunk("is2", "income_statement", "| Revenues (partial) |", 2)
        built = tree(chunks=(weaker, INCOME_CHUNK))
        self.assertEqual([c.chunk_id for c in built.statement_tables["income_statement"]], ["is", "is2"])


class ValueTests(unittest.TestCase):
    def test_annual_values_are_keyed_by_their_period_end_and_quarters_are_ignored(self):
        revenue = tree().statement_role("income_statement").line("Revenues")
        self.assertEqual({end: f.value for end, f in revenue.values.items()},
                         {"2031-12-31": 1000e6, "2030-12-31": 900e6, "2029-12-31": 800e6})

    def test_the_periods_are_the_annual_period_ends_newest_first(self):
        self.assertEqual(tree().periods, ("2031-12-31", "2030-12-31", "2029-12-31"))

    def test_a_53_week_year_is_annual(self):
        facts = [fact("Revenues", 1000e6, ("2030-12-27", "2031-12-31"))]
        self.assertIn("2031-12-31", tree(facts=facts).statement_role("income_statement").line("Revenues").values)

    def test_dimensioned_facts_are_members_never_the_line_value(self):
        class_a = {"us-gaap:StatementClassOfStockAxis": "exco:ClassAMember"}
        facts = INCOME_FACTS[1:] + [fact("Revenues", 400e6, dimensions=class_a)]
        revenue = tree(facts=facts).statement_role("income_statement").line("Revenues")
        self.assertNotIn("2031-12-31", revenue.values)
        self.assertEqual(revenue.members[("us-gaap:StatementClassOfStockAxis", "exco:ClassAMember")]["2031-12-31"].value,
                         400e6)

    def test_a_rounded_copy_collapses_into_the_most_precise_fact(self):
        facts = INCOME_FACTS + [fact("Revenues", 1.0e9, decimals=-8, chunk_id=None)]
        revenue = tree(facts=facts).statement_role("income_statement").line("Revenues")
        self.assertEqual(revenue.values["2031-12-31"].decimals, -6)
        self.assertFalse(revenue.conflict)

    def test_two_different_values_for_one_concept_and_period_mark_the_line_conflicted(self):
        facts = INCOME_FACTS + [fact("Revenues", 1040e6, chunk_id=None)]
        revenue = tree(facts=facts).statement_role("income_statement").line("Revenues")
        self.assertTrue(revenue.conflict)
        self.assertEqual(sorted(f.value for f in revenue.conflicts["2031-12-31"]), [1000e6, 1040e6])

    def test_hidden_facts_are_values_flagged_hidden(self):
        facts = INCOME_FACTS[1:] + [fact("Revenues", 1000e6, hidden=True, chunk_id=None)]
        self.assertTrue(tree(facts=facts).statement_role("income_statement").line("Revenues").values["2031-12-31"].hidden)

    def test_instants_are_keyed_by_their_date(self):
        arcs = [pres(BS_ROLE, "BalanceSheetAbstract", "Assets", 1)]
        facts = [fact("Assets", 5e6, PERIOD_END, chunk_id="bs"), fact("Assets", 4e6, "2030-12-31", chunk_id="bs")]
        built = build_tree(facts, arcs, [StatementChunk("bs", "balance_sheet", "", 5)], PERIOD_END)
        self.assertEqual(sorted(built.statement_role("balance_sheet").line("Assets").values), ["2030-12-31", "2031-12-31"])

    def test_facts_by_concept_holds_every_fact_of_the_filing(self):
        self.assertEqual(len(tree().facts_by_concept["us-gaap:Revenues"]), 4)


class FootnoteTests(unittest.TestCase):
    def test_the_notes_opening_the_next_chunk_belong_to_the_table_before_it(self):
        chunks = [("table", "| Interest on lease liabilities (2) | 64 |"),
                  ("text", "_______________\n\n(1) Included in cost of sales.\n\n(2)Included in interest expense.\n\nOther text.\n\n(3) No note."),
                  ("next", "[a] Net of amortization.\n\n| Row | 1 |"), ("last", "Plain text (1).")]
        self.assertEqual(read_footnotes(chunks), {
            "table": {"1": "Included in cost of sales.", "2": "Included in interest expense."},
            "text": {"a": "Net of amortization."}})


class NamedLinesTests(unittest.TestCase):
    def test_lines_by_amount_and_year_without_the_ones_of_a_part_of_the_company(self):
        rows = [("us-gaap:Lease", "2031-12-31", {}, "Other"), ("us-gaap:Lease", "2031-12-31", {}, "Debt"),
                ("us-gaap:Lease", "2030-12-31", {}, "Debt"), ("us-gaap:Lease", "2030-12-31", {"axis": "part"}, "Other"),
                ("us-gaap:Rent", "2031-12-31", {"axis": "part"}, "Other")]
        self.assertEqual(read_named_lines(rows), {("Lease", "2031-12-31"): ("Debt", "Other"),
                                                  ("Lease", "2030-12-31"): ("Debt",)})


if __name__ == "__main__":
    unittest.main()
