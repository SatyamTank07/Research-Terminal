"""The signed parts a calculated value is made of: they always add up to it, or there are none."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.backup import backup_candidates
from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from app.agents.specialized.financial_auditor.context.tagged.roles import Candidate, Source, candidates
from tests.financial_auditor.context.tagged.test_balance_fields import (
    ALLOWANCE, GROSS, KIND_AXIS, SEG_A, SEG_B, balance_sheet, note, note_table,
)
from tests.financial_auditor.context.tagged.test_income_fields import LEASE, leases
from tests.financial_auditor.context.tagged.test_operating_from_pretax import FINANCE_ARM, income_tree
from tests.financial_auditor.context.tagged.test_shares import counts, shares_tree
from tests.financial_auditor.context.tagged.trees import M, PERIOD_END


def parts(candidate):
    return [(sign, fact.value / M) for sign, fact in candidate.parts]


def found(tree, field):
    (candidate,) = candidates(tree, field, PERIOD_END)
    return candidate


def backed_up(tree, field):
    (candidate,) = backup_candidates(tree, FIELD_ROLES[field], PERIOD_END)
    return candidate


class PartsTests(unittest.TestCase):
    def test_debt_lines_are_added_and_the_finance_leases_subtracted(self):
        tree = balance_sheet(current_liabilities=[("ShortTermBorrowings", 20.0),
                                                  ("LongTermDebtAndCapitalLeaseObligationsCurrent", 60.0)],
                             other_liabilities=[("LongTermDebtNoncurrent", 800.0)],
                             notes={"LeaseNote": note(("FinanceLeaseLiabilityCurrent", 10.0))})
        candidate = found(tree, "short_term_debt")
        self.assertEqual(candidate.value / M, 70.0)
        self.assertEqual(parts(candidate), [(1, 20.0), (1, 60.0), (-1, 10.0)])

    def test_segments_are_added(self):
        tree = balance_sheet(current_liabilities=[("LongTermDebtCurrent", None, {"members": {SEG_A: 5.0, SEG_B: 70.0}})],
                             other_liabilities=[("LongTermDebtNoncurrent", 800.0)])
        self.assertEqual(parts(found(tree, "short_term_debt")), [(1, 5.0), (1, 70.0)])

    def test_tagged_current_parts_are_added(self):
        tree = balance_sheet(other_liabilities=[("LongTermDebtNoncurrent", 800.0)],
                             notes={"DebtNote": note(("LongTermDebt", 870.0), ("LongTermDebtCurrent", 70.0))})
        self.assertEqual(parts(found(tree, "short_term_debt")), [(1, 70.0)])

    def test_lease_interest_is_subtracted(self):
        self.assertEqual(parts(found(leases((LEASE, 30)), "interest_expense")), [(1, 100.0), (-1, 30.0)])

    def test_minority_interests_are_added_and_leave_the_parents_equity(self):
        self.assertEqual(parts(found(balance_sheet(minority=30.0, redeemable=5.0), "noncontrolling_interests")),
                         [(1, 30.0), (1, 5.0)])
        self.assertEqual(parts(found(balance_sheet(minority=30.0, parent_line=False), "stockholders_equity")),
                         [(1, 530.0), (-1, 30.0)])

    def test_an_allowance_is_subtracted_whichever_sign_it_is_tagged_with(self):
        for allowance, sign in ((15.0, -1), (-15.0, 1)):
            tree = balance_sheet(
                current_assets=[("AccountsReceivableNetCurrent", 500.0, {"row_label": "Accounts receivable, net"})],
                notes={"ReceivablesNote": note_table(
                    (GROSS, 430.0, "Trade receivables", (KIND_AXIS, "us-gaap:TradeAccountsReceivableMember")),
                    (GROSS, 85.0, "Contract assets", (KIND_AXIS, "exco:ContractsMember")),
                    (ALLOWANCE, allowance, "Less: allowance"),
                    ("AccountsReceivableNetCurrent", 500.0, "Total"))})
            candidate = found(tree, "accounts_receivable")
            self.assertEqual(candidate.value / M, 415.0)
            self.assertEqual(parts(candidate), [(1, 430.0), (sign, allowance)])

    def test_non_operating_lines_leave_pre_tax_income_with_their_signs(self):
        self.assertEqual(parts(backed_up(income_tree(), "operating_income")), [(1, 230.0), (1, 50.0), (-1, 30.0)])
        self.assertEqual(parts(backed_up(income_tree(revenue_members=FINANCE_ARM), "operating_income")),
                         [(1, 230.0), (-1, 30.0)])

    def test_treasury_shares_are_subtracted(self):
        tree = shares_tree({"Parenthetical": counts(("CommonStockSharesIssued", 1660.0),
                                                    ("TreasuryStockCommonShares", 950.0))})
        self.assertEqual(parts(backed_up(tree, "period_end_shares_outstanding")), [(1, 1660.0), (-1, 950.0)])

    def test_a_printed_line_is_its_own_part(self):
        self.assertEqual(parts(found(balance_sheet(minority=30.0), "stockholders_equity")), [(1, 500.0)])


class NoPartsTests(unittest.TestCase):
    def test_a_zero_shown_by_another_line_has_none(self):
        candidate = found(balance_sheet(), "noncontrolling_interests")
        self.assertEqual((candidate.value, candidate.parts), (0.0, ()))
        self.assertTrue(candidate.facts)

    def test_a_value_its_facts_do_not_add_up_to_has_none(self):
        facts = found(balance_sheet(), "stockholders_equity").facts
        self.assertEqual(Candidate("revenue", 499 * M, -6, facts, Source.SUM).parts, ())

    def test_a_value_read_from_the_printed_table_has_none(self):
        self.assertEqual(Candidate("revenue", 500 * M, -6, (), Source.TABLE).parts, ())


if __name__ == "__main__":
    unittest.main()
