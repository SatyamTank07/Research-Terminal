"""Balance sheet fields read by position: the subtotal lines, the single lines of the current sections, minority
interests (equity + mezzanine), debt (current + non-current borrowings, leases out) and marketable securities."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.resolve import Status, resolve_filing
from app.agents.specialized.financial_auditor.context.tagged.roles import Source, candidates
from tests.financial_auditor.context.tagged.trees import M, PERIOD_END, make_tree

BS = "balance_sheet"
INSTANT = {"duration": False}
EQUITY_WITH_MINORITY = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
SEG_AXIS = "srt:ProductOrServiceAxis"
SEG_A, SEG_B = (SEG_AXIS, "exco:MachineryMember"), (SEG_AXIS, "exco:FinanceArmMember")


def _counted(row):
    """What a row adds to its section's total: its value, else (printed by segment only) its members' sum, unless the
    row's `counts_as` option says otherwise."""
    options = row[2] if len(row) > 2 else {}
    if "counts_as" in options:
        return options["counts_as"]
    if row[1] is not None:
        return row[1]
    return sum(options.get("members", {}).values())


def balance_sheet(current_assets=(("CashAndCashEquivalentsAtCarryingValue", 200.0),), other_assets=(),
                  current_liabilities=(("AccountsPayableCurrent", 150.0),), other_liabilities=(),
                  equity=(("CommonStockValue", 100.0), ("RetainedEarningsAccumulatedDeficit", 400.0)),
                  minority=None, redeemable=None, parent_line=True, notes=None, extra_calcs=(), classified=True,
                  members=None):
    """A balance sheet whose totals add up (a balancing other-assets line closes it)."""
    current_assets, other_assets = list(current_assets), list(other_assets)
    current_liabilities, other_liabilities = list(current_liabilities), list(other_liabilities)
    parts = {child for _, child, _ in extra_calcs}
    top = lambda rows: sum(_counted(r) for r in rows if r[0] not in parts)
    parent = top(equity)
    total_equity = parent + (minority or 0.0)
    liabilities = top(current_liabilities) + top(other_liabilities)
    total = liabilities + (redeemable or 0.0) + total_equity
    other_assets.append(("OtherAssetsNoncurrent", total - top(current_assets) - top(other_assets)))
    rows, calcs = [], []

    def section(lines, total_concept, value):
        rows.extend(lines)
        if classified and total_concept:
            rows.append((total_concept, value))
            calcs.extend((total_concept, r[0], 1.0) for r in lines if r[0] not in parts)

    section(current_assets, "AssetsCurrent", top(current_assets))
    rows.extend(other_assets)
    rows.append(("Assets", total))
    calcs.extend([("Assets", "AssetsCurrent", 1.0)] if classified else [("Assets", r[0], 1.0) for r in current_assets if r[0] not in parts])
    calcs.extend(("Assets", r[0], 1.0) for r in other_assets if r[0] not in parts)
    section(current_liabilities, "LiabilitiesCurrent", top(current_liabilities))
    rows.extend(other_liabilities)
    rows.append(("Liabilities", liabilities))
    calcs.extend([("Liabilities", "LiabilitiesCurrent", 1.0)] if classified else [("Liabilities", r[0], 1.0) for r in current_liabilities if r[0] not in parts])
    calcs.extend(("Liabilities", r[0], 1.0) for r in other_liabilities if r[0] not in parts)
    if redeemable is not None:
        rows.append(("RedeemableNoncontrollingInterestEquityCarryingAmount", redeemable))
    rows.extend(equity)
    equity_concept = "StockholdersEquity" if parent_line else EQUITY_WITH_MINORITY
    if parent_line:
        rows.append(("StockholdersEquity", parent))
    calcs.extend((equity_concept, r[0], 1.0) for r in equity if r[0] not in parts)
    if minority is not None:
        rows.append(("MinorityInterest", minority))
        if parent_line:
            calcs += [(EQUITY_WITH_MINORITY, "StockholdersEquity", 1.0)]
        calcs += [(EQUITY_WITH_MINORITY, "MinorityInterest", 1.0)]
    if minority is not None or not parent_line:
        rows.append((EQUITY_WITH_MINORITY, total_equity))
    top_equity = EQUITY_WITH_MINORITY if (minority is not None or not parent_line) else "StockholdersEquity"
    rows.append(("LiabilitiesAndStockholdersEquity", total))
    calcs += [("LiabilitiesAndStockholdersEquity", "Liabilities", 1.0), ("LiabilitiesAndStockholdersEquity", top_equity, 1.0)]
    if redeemable is not None:
        calcs.append(("LiabilitiesAndStockholdersEquity", "RedeemableNoncontrollingInterestEquityCarryingAmount", 1.0))
    if members:
        rows += [(concept, None, {"members": by_member}) for concept, by_member in members.items()]
    return make_tree({BS: rows}, calcs + list(extra_calcs), notes=notes)


def values(tree, field):
    return [round(c.value / M, 3) for c in candidates(tree, field, PERIOD_END)]


def resolved(tree, field):
    return resolve_filing(tree, [PERIOD_END])[(field, PERIOD_END)]


def note(*rows):
    return [(concept, value, INSTANT) for concept, value in rows]


class TotalsTests(unittest.TestCase):
    def test_the_subtotal_lines(self):
        tree = balance_sheet(current_assets=[("CashAndCashEquivalentsAtCarryingValue", 200.0),
                                             ("AccountsReceivableNetCurrent", 300.0)],
                             current_liabilities=[("AccountsPayableCurrent", 150.0)],
                             other_liabilities=[("LongTermDebtNoncurrent", 250.0)])
        self.assertEqual(values(tree, "current_assets"), [500.0])
        self.assertEqual(values(tree, "current_liabilities"), [150.0])
        self.assertEqual(values(tree, "total_assets"), [900.0])
        self.assertEqual(values(tree, "stockholders_equity"), [500.0])

    def test_the_balance_identity_checks_total_assets(self):
        result = resolved(balance_sheet(), "total_assets")
        self.assertIs(result.status, Status.PICKED)
        self.assertIn("balance", [c.name for c in result.checks if c.result.name == "HELD"])

    def test_parent_equity_is_the_total_less_minority_interests_when_only_the_total_is_printed(self):
        tree = balance_sheet(minority=30.0, parent_line=False)
        (candidate,) = candidates(tree, "stockholders_equity", PERIOD_END)
        self.assertEqual((candidate.value / M, candidate.source), (500.0, Source.DERIVED))

    def test_an_unclassified_balance_sheet_does_not_report_current_totals(self):
        tree = balance_sheet(classified=False)
        self.assertIs(resolved(tree, "current_assets").status, Status.NOT_REPORTED)
        self.assertIs(resolved(tree, "current_liabilities").status, Status.NOT_REPORTED)


class CashTests(unittest.TestCase):
    def test_restricted_cash_is_left_out(self):
        tree = balance_sheet(current_assets=[("CashAndCashEquivalentsAtCarryingValue", 200.0), ("RestrictedCashCurrent", 20.0)])
        self.assertEqual(values(tree, "cash_and_equivalents"), [200.0])

    def test_a_combined_cash_and_restricted_line_is_used_and_says_so(self):
        tree = balance_sheet(current_assets=[("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", 220.0)])
        (candidate,) = candidates(tree, "cash_and_equivalents", PERIOD_END)
        self.assertEqual(candidate.value / M, 220.0)
        self.assertIn("restricted", candidate.reason)


class ReceivablesAndPayablesTests(unittest.TestCase):
    def test_trade_receivables_net(self):
        tree = balance_sheet(current_assets=[("AccountsReceivableNetCurrent", 300.0)])
        self.assertEqual(values(tree, "accounts_receivable"), [300.0])

    def test_a_combined_receivables_line_gives_way_to_the_trade_line_of_a_note(self):
        tree = balance_sheet(current_assets=[("AccountsNotesAndLoansReceivableNetCurrent", 400.0)],
                             notes={"ReceivablesNote": note(("AccountsReceivableNetCurrent", 330.0),
                                                            ("NotesAndLoansReceivableNetCurrent", 70.0))})
        self.assertEqual(values(tree, "accounts_receivable"), [330.0])

    def test_receivables_net_on_an_unclassified_balance_sheet(self):
        tree = balance_sheet(current_assets=[("AccountsReceivableNet", 300.0)], classified=False)
        self.assertEqual(values(tree, "accounts_receivable"), [300.0])

    def test_a_combined_concept_printed_as_plain_accounts_receivable_is_the_trade_line(self):
        tree = balance_sheet(current_assets=[("AccountsNotesAndLoansReceivableNetCurrent", 400.0,
                                              {"row_label": "Accounts receivable, net"})],
                             notes={"ReceivablesNote": note(("AccountsNotesAndLoansReceivableNetCurrent", 400.0),
                                                            ("NotesAndLoansReceivableNetCurrent", 70.0),
                                                            ("AccountsReceivableGrossNoncurrent", 9.0))})
        self.assertEqual(values(tree, "accounts_receivable"), [400.0])

    def test_an_unclassified_receivables_fact_in_a_note_does_not_narrow_a_combined_line(self):
        tree = balance_sheet(current_assets=[("ReceivablesNetCurrent", 400.0)],
                             notes={"TextNote": note(("AccountsReceivableNet", 150.0))})
        self.assertEqual(values(tree, "accounts_receivable"), [400.0])

    def test_a_combined_receivables_line_gives_way_to_gross_less_allowance(self):
        tree = balance_sheet(current_assets=[("ReceivablesNetCurrent", 400.0)],
                             notes={"ReceivablesNote": note(("AccountsReceivableGrossCurrent", 350.0),
                                                            ("AllowanceForDoubtfulAccountsReceivableCurrent", 20.0))})
        (candidate,) = candidates(tree, "accounts_receivable", PERIOD_END)
        self.assertEqual((candidate.value / M, candidate.source), (330.0, Source.DERIVED))

    def test_a_combined_line_with_no_split_anywhere_is_used_and_says_so(self):
        tree = balance_sheet(current_liabilities=[("AccountsPayableAndAccruedLiabilitiesCurrent", 500.0)])
        (candidate,) = candidates(tree, "accounts_payable", PERIOD_END)
        self.assertEqual(candidate.value / M, 500.0)
        self.assertIn("combined", candidate.reason)

    def test_a_combined_line_a_note_splits_for_another_year_only_is_a_gap_for_this_year(self):
        tree = balance_sheet(current_assets=[("AccountsNotesAndLoansReceivableNetCurrent", 400.0)],
                             notes={"ReceivablesNote": note(("AccountsReceivableNetCurrent", {"2032-12-31": 330.0}))})
        self.assertEqual(values(tree, "accounts_receivable"), [])
        self.assertTrue(resolved(tree, "accounts_receivable").status.is_gap)

    def test_a_combined_payables_line_gives_way_to_a_narrower_payables_fact(self):
        tree = balance_sheet(current_liabilities=[("AccountsPayableAndAccruedLiabilitiesCurrent", 500.0)],
                             notes={"PayablesNote": note(("AccountsPayableCurrent", 210.0),
                                                         ("AccruedLiabilitiesCurrent", 290.0),
                                                         ("AccountsPayableAndAccruedLiabilitiesCurrent", 500.0))})
        self.assertEqual(values(tree, "accounts_payable"), [210.0])

    def test_a_combined_line_a_note_breaks_down_without_a_trade_figure_is_a_gap(self):
        tree = balance_sheet(current_liabilities=[("AccountsPayableAndAccruedLiabilitiesCurrent", 500.0)],
                             notes={"PayablesNote": note(("AccruedLiabilitiesCurrent", 290.0),
                                                         ("InterestPayableCurrent", 20.0),
                                                         ("AccountsPayableAndAccruedLiabilitiesCurrent", 500.0))})
        self.assertEqual(values(tree, "accounts_payable"), [])
        self.assertTrue(resolved(tree, "accounts_payable").status.is_gap)


class InventoryTests(unittest.TestCase):
    def test_no_inventories_in_a_complete_balance_sheet_is_not_reported(self):
        self.assertIs(resolved(balance_sheet(), "inventories").status, Status.NOT_REPORTED)

    def test_materials_and_supplies_are_the_inventory_of_a_filer_with_no_inventory_line(self):
        tree = balance_sheet(current_assets=[("MaterialsSuppliesAndOther", 78.0)])
        self.assertEqual(values(tree, "inventories"), [78.0])

    def test_inventory_lines_with_no_total_are_summed(self):
        tree = balance_sheet(current_assets=[("EnergyRelatedInventory", 230.0), ("InventoryPartsAndComponentsNetOfReserves", 33.0)])
        self.assertEqual(values(tree, "inventories"), [263.0])


class MinorityInterestTests(unittest.TestCase):
    def test_equity_and_redeemable_lines_each_once(self):
        tree = balance_sheet(minority=30.0, redeemable=5.0)
        self.assertEqual(values(tree, "noncontrolling_interests"), [35.0])

    def test_none_is_zero(self):
        self.assertEqual(values(balance_sheet(), "noncontrolling_interests"), [0.0])

    def test_none_is_zero_when_only_a_total_including_minority_is_printed(self):
        self.assertEqual(values(balance_sheet(parent_line=False), "noncontrolling_interests"), [0.0])

    def test_minority_owners_shown_only_by_equity_member_are_not_zero(self):
        tree = balance_sheet(notes={"EquityStatement": [
            ("StockholdersEquity", {PERIOD_END: 520.0}, {"duration": False,
                                                         "members": {("us-gaap:StatementEquityComponentsAxis",
                                                                      "us-gaap:NoncontrollingInterestMember"): 20.0}})]})
        self.assertEqual(values(tree, "noncontrolling_interests"), [])


class DebtTests(unittest.TestCase):
    def test_short_term_is_paper_borrowings_and_current_maturities_long_term_the_noncurrent_debt(self):
        tree = balance_sheet(current_liabilities=[("CommercialPaper", 100.0), ("LongTermDebtCurrent", 50.0),
                                                  ("AccountsPayableCurrent", 150.0)],
                             other_liabilities=[("LongTermDebtNoncurrent", 800.0)])
        self.assertEqual(values(tree, "short_term_debt"), [150.0])
        self.assertEqual(values(tree, "long_term_debt"), [800.0])

    def test_finance_leases_tagged_apart_are_removed_from_lines_that_include_them(self):
        tree = balance_sheet(current_liabilities=[("LongTermDebtAndCapitalLeaseObligationsCurrent", 60.0)],
                             other_liabilities=[("LongTermDebtAndCapitalLeaseObligations", 900.0)],
                             notes={"LeaseNote": note(("FinanceLeaseLiabilityCurrent", 10.0),
                                                      ("FinanceLeaseLiabilityNoncurrent", 40.0),
                                                      ("FinanceLeaseLiability", 50.0))})
        self.assertEqual(values(tree, "short_term_debt"), [50.0])
        self.assertEqual(values(tree, "long_term_debt"), [860.0])

    def test_one_line_with_leases_loses_the_whole_lease_liability(self):
        tree = balance_sheet(current_liabilities=[("DebtCurrent", 60.0)],
                             other_liabilities=[("LongTermDebtAndCapitalLeaseObligations", 900.0)],
                             notes={"LeaseNote": note(("FinanceLeaseLiability", 45.0))})
        self.assertEqual(values(tree, "long_term_debt"), [855.0])

    def test_a_lease_amount_the_filings_own_totals_contradict_by_a_lot_is_a_gap(self):
        # Debt with leases 960 and debt alone 950 say 10 of leases sit in the lines; the lease note tags 50: the
        # 40 of disagreement is over 2% of the 960 of debt read.
        tree = balance_sheet(current_liabilities=[("LongTermDebtAndCapitalLeaseObligationsCurrent", 60.0)],
                             other_liabilities=[("LongTermDebtAndCapitalLeaseObligations", 900.0)],
                             notes={"DebtNote": note(("LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities", 960.0),
                                                     ("LongTermDebt", 950.0), ("FinanceLeaseLiabilityCurrent", 10.0),
                                                     ("FinanceLeaseLiabilityNoncurrent", 40.0))})
        self.assertEqual(values(tree, "long_term_debt"), [])
        self.assertTrue(resolved(tree, "long_term_debt").status.is_gap)

    def test_debt_alone_tagged_with_the_leases_inside_still_loses_the_leases_and_says_so(self):
        # The debt note's "total debt" (leases included) is tagged LongTermDebt and equals the with-leases total, so
        # the totals imply no leases; the lease tags add up (1 + 4 = 5) and the 5 of disagreement is under 2%.
        tree = balance_sheet(current_liabilities=[("LongTermDebtAndCapitalLeaseObligationsCurrent", 60.0)],
                             other_liabilities=[("LongTermDebtAndCapitalLeaseObligations", 900.0)],
                             notes={"DebtNote": note(("LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities", 960.0),
                                                     ("LongTermDebt", 960.0), ("FinanceLeaseLiabilityCurrent", 1.0),
                                                     ("FinanceLeaseLiabilityNoncurrent", 4.0),
                                                     ("FinanceLeaseLiability", 5.0))})
        self.assertEqual(values(tree, "short_term_debt"), [59.0])
        self.assertEqual(values(tree, "long_term_debt"), [896.0])
        (candidate,) = candidates(tree, "long_term_debt", PERIOD_END)
        self.assertIn("debt totals", candidate.reason)

    def test_debt_alone_tagged_as_principal_still_loses_the_leases(self):
        # LongTermDebt is the principal of the maturity table (955), not the carrying amount: the totals imply 5 of
        # leases, the lease tags give 8; 3 of disagreement on 960 of debt is under 2%.
        tree = balance_sheet(current_liabilities=[("LongTermDebtAndCapitalLeaseObligationsCurrent", 60.0)],
                             other_liabilities=[("LongTermDebtAndCapitalLeaseObligations", 900.0)],
                             notes={"DebtNote": note(("LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities", 960.0),
                                                     ("LongTermDebt", 955.0), ("FinanceLeaseLiabilityCurrent", 2.0),
                                                     ("FinanceLeaseLiabilityNoncurrent", 6.0))})
        self.assertEqual(values(tree, "short_term_debt"), [58.0])
        self.assertEqual(values(tree, "long_term_debt"), [894.0])

    def test_lease_tags_that_do_not_add_up_are_a_gap(self):
        # Current 1 + non-current 4 is not the 9 tagged as the whole lease liability.
        tree = balance_sheet(current_liabilities=[("LongTermDebtAndCapitalLeaseObligationsCurrent", 60.0)],
                             other_liabilities=[("LongTermDebtAndCapitalLeaseObligations", 900.0)],
                             notes={"LeaseNote": note(("FinanceLeaseLiabilityCurrent", 1.0),
                                                      ("FinanceLeaseLiabilityNoncurrent", 4.0),
                                                      ("FinanceLeaseLiability", 9.0))})
        self.assertEqual(values(tree, "long_term_debt"), [])
        self.assertTrue(resolved(tree, "long_term_debt").status.is_gap)

    def test_leases_with_no_amount_tagged_keep_the_line_and_say_so(self):
        tree = balance_sheet(current_liabilities=[("DebtCurrent", 60.0)],
                             other_liabilities=[("LongTermDebtAndCapitalLeaseObligations", 900.0)])
        (candidate,) = candidates(tree, "long_term_debt", PERIOD_END)
        self.assertEqual(candidate.value / M, 900.0)
        self.assertIn("lease", candidate.reason)

    def test_a_note_fact_repeating_a_balance_sheet_line_is_not_added_twice(self):
        tree = balance_sheet(current_liabilities=[("DebtCurrent", 60.0)],
                             other_liabilities=[("LongTermDebtNoncurrent", 800.0)],
                             notes={"DebtNote": note(("LongTermDebtNoncurrent", 800.0), ("DebtCurrent", 60.0))})
        self.assertEqual(values(tree, "long_term_debt"), [800.0])
        self.assertEqual(values(tree, "short_term_debt"), [60.0])

    def test_captive_finance_borrowings_are_included(self):
        tree = balance_sheet(current_liabilities=[("ShortTermBorrowings", 100.0),
                                                  ("exco:FinancialServicesBorrowingsCurrent", 300.0)],
                             other_liabilities=[("LongTermDebtNoncurrent", 800.0),
                                                ("exco:FinancialServicesLongTermBorrowings", 1200.0)])
        self.assertEqual(values(tree, "short_term_debt"), [400.0])
        self.assertEqual(values(tree, "long_term_debt"), [2000.0])

    def test_debt_printed_only_by_segment_is_the_segments_sum_when_the_totals_add_up(self):
        tree = balance_sheet(current_liabilities=[("ShortTermBorrowings", 100.0),
                                                  ("LongTermDebtCurrent", None, {"members": {SEG_A: 5.0, SEG_B: 70.0}}),
                                                  ("AccountsPayableCurrent", 150.0)],
                             other_liabilities=[("LongTermDebtNoncurrent", None,
                                                 {"members": {SEG_A: 800.0, SEG_B: 1200.0}})])
        self.assertEqual(values(tree, "short_term_debt"), [175.0])
        self.assertEqual(values(tree, "long_term_debt"), [2000.0])
        (candidate,) = candidates(tree, "long_term_debt", PERIOD_END)
        self.assertIn("segment", candidate.reason)

    def test_a_segment_value_tagged_again_outside_the_balance_sheet_is_not_added(self):
        # A segment note tags the finance arm's debt again under another member: only the statement's own count.
        tree = balance_sheet(current_liabilities=[("LongTermDebtCurrent", None, {"members": {SEG_A: 5.0, SEG_B: 70.0}}),
                                                  ("AccountsPayableCurrent", 150.0)],
                             other_liabilities=[("LongTermDebtNoncurrent", None,
                                                 {"members": {SEG_A: 800.0, SEG_B: 1200.0}})],
                             notes={"SegmentNote": [("LongTermDebtNoncurrent", None,
                                                     {"members": {(SEG_AXIS, "exco:FinanceSegmentMember"): 1200.0}})]})
        self.assertEqual(values(tree, "long_term_debt"), [2000.0])

    def test_segments_that_do_not_close_the_total_are_a_gap(self):
        # The current-liabilities total counts 90 for the line; the printed segments give 75.
        tree = balance_sheet(current_liabilities=[("LongTermDebtCurrent", None,
                                                   {"members": {SEG_A: 5.0, SEG_B: 70.0}, "counts_as": 90.0}),
                                                  ("AccountsPayableCurrent", 150.0)],
                             other_liabilities=[("LongTermDebtNoncurrent", 800.0)])
        self.assertEqual(values(tree, "short_term_debt"), [])
        self.assertTrue(resolved(tree, "short_term_debt").status.is_gap)

    def test_debt_printed_only_by_segment_outside_any_total_is_a_gap(self):
        axis = "dei:LegalEntityAxis"
        tree = balance_sheet(current_liabilities=[("ShortTermBorrowings", 100.0)],
                             members={"LongTermDebtNoncurrent": {(axis, "exco:MachineryMember"): 800.0,
                                                                 (axis, "exco:FinanceMember"): 1200.0}})
        self.assertEqual(values(tree, "long_term_debt"), [])
        self.assertEqual(values(tree, "short_term_debt"), [])

    def test_no_debt_line_and_no_debt_tag_anywhere_is_no_debt(self):
        tree = balance_sheet(other_liabilities=[("OtherLiabilitiesNoncurrent", 300.0)])
        for field in ("short_term_debt", "long_term_debt"):
            result = resolved(tree, field)
            self.assertFalse(result.status.is_gap)
            self.assertEqual(result.value, 0.0)
        (candidate,) = candidates(tree, "long_term_debt", PERIOD_END)
        self.assertIn("no debt", candidate.reason)

    def test_no_debt_line_but_debt_tagged_in_a_note_is_a_gap(self):
        # The debt sits inside another balance-sheet line: the note tags it, the statement does not show it.
        tree = balance_sheet(other_liabilities=[("OtherLiabilitiesNoncurrent", 300.0)],
                             notes={"DebtNote": note(("LongTermDebt", 250.0))})
        for field in ("short_term_debt", "long_term_debt"):
            self.assertTrue(resolved(tree, field).status.is_gap)
        self.assertIn("LongTermDebt", resolved(tree, "long_term_debt").reason)

    def test_an_undrawn_credit_line_or_a_zero_debt_tag_is_not_debt(self):
        tree = balance_sheet(other_liabilities=[("OtherLiabilitiesNoncurrent", 300.0)],
                             notes={"CreditNote": note(("LineOfCreditFacilityMaximumBorrowingCapacity", 1000.0),
                                                       ("exco:RevolvingCreditFacilityRemainingBorrowingCapacity", 1000.0),
                                                       ("LongTermDebt", 0.0))})
        for field in ("short_term_debt", "long_term_debt"):
            self.assertEqual(resolved(tree, field).value, 0.0)

    def test_no_current_debt_line_and_a_total_equal_to_the_noncurrent_line_means_none_is_current(self):
        tree = balance_sheet(other_liabilities=[("LongTermDebtNoncurrent", 800.0)],
                             notes={"DebtNote": note(("LongTermDebt", 800.0), ("LongTermDebtCurrent", 70.0))})
        self.assertEqual(values(tree, "short_term_debt"), [0.0])

    def test_no_current_debt_line_reads_the_tagged_current_parts(self):
        tree = balance_sheet(other_liabilities=[("LongTermDebtNoncurrent", 800.0)],
                             notes={"DebtNote": note(("LongTermDebt", 870.0), ("LongTermDebtCurrent", 70.0),
                                                     ("ShortTermBorrowings", 5.0))})
        self.assertEqual(values(tree, "short_term_debt"), [75.0])

    def test_an_equity_line_with_debt_words_is_not_debt(self):
        tree = balance_sheet(other_liabilities=[("LongTermDebtNoncurrent", 800.0)],
                             current_liabilities=[("DebtCurrent", 60.0)],
                             equity=[("CommonStockValue", 100.0), ("exco:ReserveForEsopDebtRetirement", -40.0),
                                     ("RetainedEarningsAccumulatedDeficit", 440.0)])
        self.assertEqual(values(tree, "long_term_debt"), [800.0])


class MarketableSecuritiesTests(unittest.TestCase):
    def test_current_plus_noncurrent(self):
        tree = balance_sheet(current_assets=[("MarketableSecuritiesCurrent", 100.0)],
                             other_assets=[("MarketableSecuritiesNoncurrent", 300.0)])
        self.assertEqual(values(tree, "marketable_securities"), [400.0])

    def test_a_long_term_investment_line_with_no_breakdown_gives_no_candidate(self):
        tree = balance_sheet(current_assets=[("ShortTermInvestments", 50.0)], other_assets=[("LongTermInvestments", 80.0)])
        self.assertEqual(values(tree, "marketable_securities"), [])
        self.assertTrue(resolved(tree, "marketable_securities").status.is_gap)

    def test_equity_method_stakes_are_out(self):
        tree = balance_sheet(current_assets=[("ShortTermInvestments", 50.0)], other_assets=[("EquityMethodInvestments", 500.0)])
        self.assertEqual(values(tree, "marketable_securities"), [50.0])

    def test_securities_a_note_places_in_noncurrent_lines_no_statement_line_shows_make_it_a_gap(self):
        tree = balance_sheet(current_assets=[("ShortTermInvestments", 50.0)],
                             notes={"FairValueNote": note(("AvailableForSaleSecuritiesDebtSecuritiesNoncurrent", 90.0))})
        self.assertEqual(values(tree, "marketable_securities"), [])

    def test_securities_located_by_member_in_other_noncurrent_assets_make_it_a_gap(self):
        location = ("us-gaap:BalanceSheetLocationAxis", "us-gaap:OtherNoncurrentAssetsMember")
        tree = balance_sheet(current_assets=[("ShortTermInvestments", 50.0)],
                             notes={"SecuritiesNote": [("EquitySecuritiesFVNINoncurrent", None,
                                                        {"duration": False, "members": {location: 160.0}})]})
        self.assertEqual(values(tree, "marketable_securities"), [])

    def test_private_stakes_located_in_other_assets_do_not_block(self):
        location = ("us-gaap:BalanceSheetLocationAxis", "us-gaap:OtherNoncurrentAssetsMember")
        tree = balance_sheet(current_assets=[("ShortTermInvestments", 50.0)],
                             notes={"SecuritiesNote": [("EquitySecuritiesWithoutReadilyDeterminableFairValueAmount", None,
                                                        {"duration": False, "members": {location: 40.0}})]})
        self.assertEqual(values(tree, "marketable_securities"), [50.0])

    def test_none_printed_is_not_reported(self):
        self.assertIs(resolved(balance_sheet(), "marketable_securities").status, Status.NOT_REPORTED)


if __name__ == "__main__":
    unittest.main()
