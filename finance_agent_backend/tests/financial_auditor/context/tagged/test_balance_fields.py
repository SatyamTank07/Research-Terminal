"""Balance sheet fields read by position: the subtotal lines, the single lines of the current sections, minority
interests (equity + mezzanine), debt (current + non-current borrowings, leases out) and marketable securities."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.fields import securities_apart, whole_debt
from app.agents.specialized.financial_auditor.context.tagged.resolve import Status, resolve_filing
from app.agents.specialized.financial_auditor.context.tagged.roles import Source, Unresolved, candidates
from tests.financial_auditor.context.tagged.trees import M, PERIOD_END, PRIOR_END, make_tree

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
                  members=None, named_lines=None):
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
    return make_tree({BS: rows}, calcs + list(extra_calcs), notes=notes, named_lines=named_lines)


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


KIND_AXIS = "us-gaap:AccountsNotesLoansAndFinancingReceivableByReceivableTypeAxis"
PRODUCT_AXIS = "srt:ProductOrServiceAxis"
SEGMENT_AXIS = "us-gaap:StatementBusinessSegmentsAxis"
ALLOWANCE = "AllowanceForDoubtfulAccountsReceivableCurrent"
GROSS = "AccountsReceivableGrossCurrent"


def note_table(*rows, chunk_id="note"):
    """The rows of one printed note table: (concept, value, label), or (concept, value, label, (axis, member))."""
    out = []
    for concept, value, label, *member in rows:
        options = {**INSTANT, "chunk_id": chunk_id, "row_label": label}
        if member:
            options.update(members={member[0]: value}, member_labels={member[0][1]: label})
        out.append((concept, None if member else value, options))
    return out


class ReceivablesSplitByANoteTests(unittest.TestCase):
    """The balance-sheet line holds more than customers owe, and a note prints its parts."""

    LINE = ("AccountsReceivableNetCurrent", 500.0, {"row_label": "Accounts receivable, net"})
    TOTAL = ("AccountsReceivableNetCurrent", 500.0, "Total accounts receivable, net")

    def tree(self, *rows, line=LINE, **notes):
        tables = {"ReceivablesNote": note_table(*rows)} if rows else {}
        return balance_sheet(current_assets=[line], notes={**tables, **notes})

    def test_the_customer_parts_less_the_allowance(self):
        tree = self.tree((GROSS, 430.0, "Trade receivables", (KIND_AXIS, "us-gaap:TradeAccountsReceivableMember")),
                         (GROSS, 60.0, "Contract assets", (KIND_AXIS, "exco:ContractsMember")),
                         (GROSS, 490.0, "Total accounts receivable"),
                         ("OtherReceivablesNetCurrent", 25.0, "Other current receivables"),
                         (ALLOWANCE, 15.0, "Less: allowance for credit losses"), self.TOTAL)
        (candidate,) = candidates(tree, "accounts_receivable", PERIOD_END)
        self.assertEqual((candidate.value / M, candidate.source), (415.0, Source.DERIVED))
        self.assertIn("Contract assets", candidate.reason)
        self.assertIs(resolved(tree, "accounts_receivable").status, Status.PICKED)

    def test_a_combined_concept_printed_as_accounts_receivable_is_split_too(self):
        line = ("AccountsAndOtherReceivablesNetCurrent", 500.0, {"row_label": "Accounts receivable, net"})
        tree = self.tree((GROSS, 440.0, "Trade receivables", (KIND_AXIS, "us-gaap:TradeAccountsReceivableMember")),
                         (GROSS, 60.0, "Contract assets", (KIND_AXIS, "exco:ContractsMember")),
                         ("AccountsAndOtherReceivablesNetCurrent", 500.0, "Total"), line=line)
        self.assertEqual(values(tree, "accounts_receivable"), [440.0])

    def test_billed_and_unbilled_sales_are_both_customers(self):
        tree = self.tree((GROSS, 250.0, "Billed accounts receivable", (KIND_AXIS, "exco:BilledRevenuesMember")),
                         (GROSS, 150.0, "Unbilled revenue", (KIND_AXIS, "exco:UnbilledRevenuesMember")),
                         (GROSS, 120.0, "Insurance receivable", (KIND_AXIS, "exco:InsuranceReceivableMember")),
                         (ALLOWANCE, 20.0, "Allowance"), self.TOTAL)
        self.assertEqual(values(tree, "accounts_receivable"), [380.0])

    def test_a_part_named_like_the_filers_revenue_is_customers(self):
        revenue = [("RevenueFromContractWithCustomerExcludingAssessedTax", None,
                    {"duration": True, "members": {(PRODUCT_AXIS, "exco:LodgingMember"): 900.0}})]
        tree = self.tree((GROSS, 430.0, "Lodging", (PRODUCT_AXIS, "exco:LodgingMember")),
                         (GROSS, 70.0, "Joint interest", (PRODUCT_AXIS, "exco:JointInterestMember")), self.TOTAL,
                         RevenueNote=revenue)
        self.assertEqual(values(tree, "accounts_receivable"), [430.0])

    def test_parts_that_do_not_add_up_leave_the_line_as_it_is(self):
        tree = self.tree((GROSS, 300.0, "Trade receivables", (KIND_AXIS, "us-gaap:TradeAccountsReceivableMember")),
                         (GROSS, 60.0, "Contract assets", (KIND_AXIS, "exco:ContractsMember")), self.TOTAL)
        self.assertEqual(values(tree, "accounts_receivable"), [500.0])

    def test_a_part_we_cannot_name_is_a_gap_that_names_it(self):
        tree = self.tree((GROSS, 430.0, "Trade receivables", (KIND_AXIS, "us-gaap:TradeAccountsReceivableMember")),
                         (GROSS, 70.0, "Zebra balances", (KIND_AXIS, "exco:ZebraMember")), self.TOTAL)
        result = resolved(tree, "accounts_receivable")
        self.assertTrue(result.status.is_gap)
        self.assertIn("Zebra balances", result.reason)

    def test_a_part_with_both_kinds_of_words_is_a_gap(self):
        tree = self.tree((GROSS, 430.0, "Trade receivables", (KIND_AXIS, "us-gaap:TradeAccountsReceivableMember")),
                         (GROSS, 70.0, "Trade notes receivable", (KIND_AXIS, "exco:TradeNotesMember")), self.TOTAL)
        self.assertTrue(resolved(tree, "accounts_receivable").status.is_gap)

    def test_sales_tax_is_not_a_customer_balance(self):
        tree = self.tree((GROSS, 430.0, "Trade receivables", (KIND_AXIS, "us-gaap:TradeAccountsReceivableMember")),
                         (GROSS, 70.0, "Sales tax receivable", (KIND_AXIS, "exco:SalesTaxMember")), self.TOTAL)
        self.assertEqual(values(tree, "accounts_receivable"), [430.0])

    def test_customers_and_an_unspecified_other_part_keep_the_line(self):
        tree = self.tree((GROSS, 430.0, "Trade receivables", (KIND_AXIS, "us-gaap:TradeAccountsReceivableMember")),
                         (GROSS, 70.0, "Other", (KIND_AXIS, "exco:RetailAndOtherMember")), self.TOTAL)
        self.assertEqual(values(tree, "accounts_receivable"), [500.0])

    def test_gross_less_allowance_alone_is_not_a_split(self):
        tree = self.tree((GROSS, 520.0, "Total receivables"), (ALLOWANCE, 20.0, "Allowance"), self.TOTAL)
        self.assertEqual(values(tree, "accounts_receivable"), [500.0])

    def test_a_split_by_business_segment_is_not_a_split_by_kind(self):
        tree = self.tree((GROSS, 430.0, "Machines", (SEGMENT_AXIS, "exco:MachinesMember")),
                         (GROSS, 70.0, "Contract services", (SEGMENT_AXIS, "exco:ServicesMember")), self.TOTAL)
        self.assertEqual(values(tree, "accounts_receivable"), [500.0])

    def test_a_split_across_columns_is_not_read_as_parts(self):
        tree = self.tree((GROSS, 430.0, "Accounts receivable", (KIND_AXIS, "exco:PlanReceivablesMember")),
                         (GROSS, 70.0, "Accounts receivable", (KIND_AXIS, "exco:OtherReceivablesMember")), self.TOTAL)
        self.assertEqual(values(tree, "accounts_receivable"), [500.0])

    def test_an_equal_amount_of_another_kind_does_not_make_a_table_the_split(self):
        tree = self.tree((GROSS, 430.0, "Trade receivables", (KIND_AXIS, "us-gaap:TradeAccountsReceivableMember")),
                         (GROSS, 70.0, "Contract assets", (KIND_AXIS, "exco:ContractsMember")),
                         ("DebtInstrumentCarryingAmount", 500.0, "Total"))
        self.assertEqual(values(tree, "accounts_receivable"), [500.0])

    def test_two_notes_that_give_different_customer_amounts_are_not_guessed_between(self):
        other = note_table((GROSS, 410.0, "Trade receivables", (KIND_AXIS, "us-gaap:TradeAccountsReceivableMember")),
                           (GROSS, 90.0, "Contract assets", (KIND_AXIS, "exco:ContractsMember")), self.TOTAL,
                           chunk_id="second")
        tree = self.tree((GROSS, 430.0, "Trade receivables", (KIND_AXIS, "us-gaap:TradeAccountsReceivableMember")),
                         (GROSS, 70.0, "Contract assets", (KIND_AXIS, "exco:ContractsMember")), self.TOTAL,
                         SecondNote=other)
        self.assertTrue(resolved(tree, "accounts_receivable").status.is_gap)


class PayablesSplitByANoteTests(unittest.TestCase):
    """The balance-sheet line holds more than suppliers are owed, and a note prints its parts."""

    PLAIN = ("AccountsPayableCurrent", 500.0, {"row_label": "Accounts payable"})
    MIXED = ("AccountsPayableAndAccruedLiabilitiesCurrent", 500.0, {"row_label": "Accounts payable and accrued liabilities"})
    PLAIN_TOTAL = ("AccountsPayableCurrent", 500.0, "Accounts payable")
    MIXED_TOTAL = ("AccountsPayableAndAccruedLiabilitiesCurrentAndNoncurrent", 500.0, "Total")

    def tree(self, line, *rows):
        return balance_sheet(current_liabilities=[line], notes={"PayablesNote": note_table(*rows)})

    def test_trade_and_supplier_finance_are_both_supplier_bills(self):
        tree = self.tree(self.PLAIN, self.PLAIN_TOTAL, ("AccountsPayableTradeCurrent", 280.0, "Trade payables"),
                         ("SupplierFinanceProgramObligationCurrent", 70.0, "Supply chain finance programs"),
                         ("exco:PartnerPayables", 120.0, "Revenue sharing and other partner payables(a)"),
                         ("OtherSundryLiabilitiesCurrent", 30.0, "Sundry payables"))
        (candidate,) = candidates(tree, "accounts_payable", PERIOD_END)
        self.assertEqual((candidate.value / M, candidate.source), (350.0, Source.DERIVED))
        self.assertIn("partner payables", candidate.reason)

    def test_a_mixed_line_takes_the_trade_row_tagged_with_an_unclassified_concept(self):
        tree = self.tree(self.MIXED, self.MIXED_TOTAL,
                         ("AccountsPayableCurrentAndNoncurrent", 350.0, "Trade accounts payable"),
                         ("exco:AccruedGasPayable", 50.0, "Accrued gas payable"),
                         ("AccruedLiabilitiesCurrentAndNoncurrent", 100.0, "Accrued liabilities"))
        self.assertEqual(values(tree, "accounts_payable"), [350.0])

    def test_two_other_rows_and_a_trade_row_tagged_by_party(self):
        party = "us-gaap:RelatedPartyTransactionsByRelatedPartyAxis"
        trade = "AccountsPayableTradeCurrentAndNoncurrent"
        tree = self.tree(self.MIXED, self.MIXED_TOTAL,
                         (trade, 300.0, "Trade payables", (party, "us-gaap:NonrelatedPartyMember")),
                         (trade, 10.0, "Payables to unconsolidated affiliates", (party, "us-gaap:RelatedPartyMember")),
                         ("AccountsPayableOtherCurrentAndNoncurrent", 40.0, "Other"),
                         ("AccruedEmployeeBenefitsCurrentAndNoncurrent", 90.0, "Employee benefits"),
                         ("OtherAccruedLiabilitiesCurrentAndNoncurrent", 60.0, "Other"))
        self.assertEqual(values(tree, "accounts_payable"), [300.0])

    def test_a_part_we_cannot_name_is_a_gap_that_names_it(self):
        tree = self.tree(self.PLAIN, self.PLAIN_TOTAL, ("AccountsPayableTradeCurrent", 280.0, "Trade payables"),
                         ("exco:ZebraBalances", 220.0, "Zebra balances"))
        result = resolved(tree, "accounts_payable")
        self.assertTrue(result.status.is_gap)
        self.assertIn("Zebra balances", result.reason)

    def test_parts_that_do_not_add_up_leave_the_line_as_it_is(self):
        tree = self.tree(self.PLAIN, self.PLAIN_TOTAL, ("AccountsPayableTradeCurrent", 280.0, "Trade payables"),
                         ("AccruedLiabilitiesCurrent", 100.0, "Accrued liabilities"))
        self.assertEqual(values(tree, "accounts_payable"), [500.0])

    def test_a_supplier_finance_balance_alone_in_a_note_changes_nothing(self):
        tree = self.tree(self.PLAIN, ("SupplierFinanceProgramObligationCurrent", 70.0, "Outstanding obligations"))
        self.assertEqual(values(tree, "accounts_payable"), [500.0])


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
        self.assertIn("debt totals", candidate.caution)
        self.assertNotIn("debt totals", candidate.reason)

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
        self.assertIn("no lease amount tagged", candidate.caution)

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

    def test_a_debt_tag_that_is_not_in_dollars_is_not_debt(self):
        # The number of loans of a credit agreement, a rate, a conversion price per share.
        tree = balance_sheet(other_liabilities=[("OtherLiabilitiesNoncurrent", 300.0)], notes={"CreditNote": [
            ("exco:DebtInstrumentNumberOfLoans", 3.0, {**INSTANT, "unit": "exco:loan"}),
            ("exco:DebtInstrumentStatedPercentage", 0.05, {**INSTANT, "unit": "xbrli:pure"}),
            ("exco:DebtInstrumentConversionPrice", 92.3, {**INSTANT, "unit": "iso4217:USD/xbrli:shares"})]})
        for field in ("short_term_debt", "long_term_debt"):
            self.assertEqual(resolved(tree, field).value, 0.0)

    def test_a_dollar_amount_beside_a_count_of_the_same_kind_is_still_a_gap(self):
        tree = balance_sheet(other_liabilities=[("OtherLiabilitiesNoncurrent", 300.0)], notes={"CreditNote": [
            ("exco:DebtInstrumentNumberOfLoans", 3.0, {**INSTANT, "unit": "exco:loan"}),
            ("exco:BankBorrowings", 25.0, INSTANT)]})
        self.assertTrue(resolved(tree, "long_term_debt").status.is_gap)

    def test_a_standard_tag_outside_the_list_is_debt_by_its_words(self):
        tree = balance_sheet(current_liabilities=[("AccountsPayableCurrent", 150.0), ("NotesPayableRelatedPartiesClassifiedCurrent", 20.0)],
                             other_liabilities=[("ConvertibleLongTermNotesPayable", 980.0), ("OtherLiabilitiesNoncurrent", 40.0)])
        self.assertEqual(values(tree, "short_term_debt"), [20.0])
        self.assertEqual(values(tree, "long_term_debt"), [980.0])

    def test_liabilities_other_than_debt_are_not_debt(self):
        tree = balance_sheet(current_liabilities=[("DebtCurrent", 60.0)],
                             other_liabilities=[("LongTermDebtNoncurrent", 800.0),
                                                ("LiabilitiesOtherThanLongtermDebtNoncurrent", 130.0)])
        self.assertEqual(values(tree, "long_term_debt"), [800.0])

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


class WholeDebtTests(unittest.TestCase):
    """Total debt of a balance sheet with no current section, where only the short / long split is unknown."""

    ARMS = [("NotesPayable", 1600.0), ("exco:FinancialServicesDebt", 500.0)]

    def assert_unknown(self, tree):
        with self.assertRaises(Unresolved):
            whole_debt(tree, PERIOD_END)

    def test_it_is_the_sum_of_the_debt_lines_while_short_and_long_stay_gaps(self):
        tree = balance_sheet(other_liabilities=self.ARMS, classified=False)
        self.assertEqual(whole_debt(tree, PERIOD_END).value / M, 2100.0)
        for field in ("short_term_debt", "long_term_debt"):
            self.assertIs(resolved(tree, field).status, Status.GAP_AMBIGUOUS)

    def test_finance_leases_tagged_apart_are_taken_out(self):
        tree = balance_sheet(current_liabilities=[("DebtCurrent", 100.0)],
                             other_liabilities=[("exco:LongTermDebtAndFinanceLeasesNoncurrent", 900.0)], classified=False,
                             notes={"LeaseNote": note(("FinanceLeaseLiabilityNoncurrent", 40.0))})
        self.assertEqual(whole_debt(tree, PERIOD_END).value / M, 960.0)

    def test_a_balance_sheet_with_a_current_section_has_no_such_total(self):
        self.assert_unknown(balance_sheet(current_liabilities=[("DebtCurrent", 100.0)],
                                          other_liabilities=[("LongTermDebtNoncurrent", 900.0)]))

    def test_a_subtotal_printed_beside_its_parts_is_not_added_to_them(self):
        lines = [("ShortTermBorrowings", 100.0), ("LongTermDebtNoncurrent", 900.0)]
        combined = "DebtLongtermAndShorttermCombinedAmount"
        linked = balance_sheet(other_liabilities=lines + [(combined, 1000.0)], classified=False,
                               extra_calcs=[(combined, name, 1.0) for name, _ in lines])
        self.assertEqual(whole_debt(linked, PERIOD_END).value / M, 1000.0)
        # The filing does not say that it is their sum: the liabilities do not add up with all three.
        self.assert_unknown(balance_sheet(other_liabilities=lines + [(combined, 1000.0, {"counts_as": 0.0})],
                                          classified=False))

    def test_a_debt_part_the_sheet_does_not_print_leaves_it_unknown(self):
        self.assert_unknown(balance_sheet(other_liabilities=self.ARMS, classified=False,
                                          notes={"DebtNote": note(("LongTermDebtCurrent", 70.0))}))
        self.assert_unknown(balance_sheet(other_liabilities=[("ShortTermBorrowings", 100.0)], classified=False,
                                          notes={"DebtNote": note(("LongTermDebtNoncurrent", 900.0))}))

    def test_a_debt_line_printed_only_by_segment_leaves_it_unknown(self):
        self.assert_unknown(balance_sheet(other_liabilities=self.ARMS, classified=False,
                                          members={"LongTermDebt": {SEG_A: 300.0, SEG_B: 200.0}}))


    def test_credit_lines_term_loans_and_bank_advances_are_debt(self):
        for line in ("LineOfCredit", "AdvancesFromFederalHomeLoanBanks", "JuniorSubordinatedNotes",
                     "exco:UnsecuredTermLoansNet", "exco:RevolvingCreditFacility", "exco:DebtNetOfIssuanceCost",
                     "exco:DebtOfConsolidatedVariableInterestEntities"):
            with self.subTest(line=line):
                tree = balance_sheet(other_liabilities=[("SeniorNotes", 3000.0), (line, 1000.0)], classified=False)
                self.assertEqual(whole_debt(tree, PERIOD_END).value / M, 4000.0)

    def test_a_line_that_may_be_borrowing_leaves_it_unknown(self):
        for line in ("exco:ConstructionLoans", "exco:MortgagesOnProperties", "LongTermDebtFairValue",
                     "exco:DebtAndAccruedInterest"):
            with self.subTest(line=line):
                self.assert_unknown(balance_sheet(other_liabilities=self.ARMS + [(line, 1000.0)], classified=False))

    def test_a_larger_debt_total_in_a_note_leaves_it_unknown(self):
        def tagged(concept, value):
            return balance_sheet(other_liabilities=self.ARMS, classified=False, notes={"N": note((concept, value))})
        combined = "DebtLongtermAndShorttermCombinedAmount"
        for concept, value in (("LongTermDebt", 2500.0), (combined, 2500.0), (combined, 1700.0)):
            with self.subTest(concept=concept, value=value):
                self.assert_unknown(tagged(concept, value))
        # The principal before issuance costs, and long-term debt without the short-term borrowings.
        for value in (2120.0, 1700.0):
            self.assertEqual(whole_debt(tagged("LongTermDebt", value), PERIOD_END).value / M, 2100.0)


class DebtTotalBesideItsPartsTests(unittest.TestCase):
    """A printed total of the debt lines is never added to them."""

    COMBINED = "DebtLongtermAndShorttermCombinedAmount"
    PARTS = [("ShortTermBorrowings", 100.0), ("LongTermDebtNoncurrent", 900.0)]

    def debt(self, tree):
        return [resolved(tree, field).value for field in ("short_term_debt", "long_term_debt")]

    def test_a_linked_total_leaves_the_parts(self):
        for total in (self.COMBINED, "exco:TotalDebt"):
            with self.subTest(total=total):
                tree = balance_sheet(other_liabilities=self.PARTS + [(total, 1000.0)], classified=False,
                                     extra_calcs=[(total, name, 1.0) for name, _ in self.PARTS])
                self.assertEqual(self.debt(tree), [100.0 * M, 900.0 * M])

    def test_a_linked_total_that_does_not_add_up_is_unknown(self):
        tree = balance_sheet(other_liabilities=self.PARTS + [(self.COMBINED, 1300.0)], classified=False,
                             extra_calcs=[(self.COMBINED, name, 1.0) for name, _ in self.PARTS])
        self.assertEqual(self.debt(tree), [None, None])

    def test_an_unlinked_total_is_unknown(self):
        for total in (self.COMBINED, "exco:TotalDebt"):
            with self.subTest(total=total):
                self.assertEqual(self.debt(balance_sheet(
                    other_liabilities=self.PARTS + [(total, 1000.0, {"counts_as": 0.0})], classified=False)), [None, None])

    def test_a_combined_line_alone_gives_the_total_but_not_the_split(self):
        tree = balance_sheet(other_liabilities=[(self.COMBINED, 1000.0)], classified=False,
                             notes={"N": note(("LongTermDebt", 1000.0))})
        self.assertEqual(self.debt(tree), [None, None])
        self.assertEqual(whole_debt(tree, PERIOD_END).value / M, 1000.0)


class BorrowingLineTests(unittest.TestCase):
    """Borrowing on a balance sheet with current sections: read, or unknown, never left out without a word."""

    def sheet(self, *lines, **options):
        return balance_sheet(current_liabilities=[("LongTermDebtCurrent", 50.0)],
                             other_liabilities=[("LongTermDebtNoncurrent", 900.0), *lines], **options)

    def test_a_credit_line_is_long_term_debt(self):
        self.assertEqual(values(self.sheet(("LineOfCredit", 700.0)), "long_term_debt"), [1600.0])

    def test_current_debt_net_of_its_costs_is_read(self):
        tree = balance_sheet(current_liabilities=[("exco:DebtCurrentNetOfIssuanceCost", 70.0)],
                             other_liabilities=[("LongTermDebtNoncurrent", 900.0)])
        self.assertEqual(values(tree, "short_term_debt"), [70.0])

    def test_a_line_that_may_be_borrowing_makes_both_parts_unknown(self):
        for field in ("short_term_debt", "long_term_debt"):
            found = resolved(self.sheet(("exco:EquipmentLoans", 40.0)), field)
            self.assertIs(found.status, Status.GAP_AMBIGUOUS)
            self.assertIn("EquipmentLoans", found.reason)

    def test_lines_that_only_speak_of_debt_change_nothing(self):
        for line in ("exco:AccruedInterestOnDebt", "exco:LiabilitiesOtherThanLongTermDebt", "exco:LoanServicingLiability",
                     "exco:DebtIssuanceCosts", "CustomerDepositsNoncurrent"):
            with self.subTest(line=line):
                self.assertEqual(values(self.sheet((line, 40.0)), "long_term_debt"), [900.0])

    def test_an_unread_line_printed_as_nil_changes_nothing(self):
        self.assertEqual(values(self.sheet(("exco:EquipmentLoans", 0.0)), "long_term_debt"), [900.0])

    def test_loans_among_the_assets_are_not_borrowing(self):
        tree = self.sheet(other_assets=[("exco:MortgageLoansHeld", 500.0)])
        self.assertEqual(values(tree, "long_term_debt"), [900.0])


class NamedLeaseLineTests(unittest.TestCase):
    """The filing says which balance-sheet line holds each part of its finance leases. Printed: short-term debt 100,
    long-term debt with leases 900; leases 30 within a year and 40 after it."""

    CURRENT, REST = "FinanceLeaseLiabilityCurrent", "FinanceLeaseLiabilityNoncurrent"
    LONG = "LongTermDebtAndCapitalLeaseObligations"

    def debt(self, current=None, rest=None, parts=((CURRENT, 30.0), (REST, 40.0)), short="ShortTermBorrowings"):
        named = {(part, PERIOD_END): lines for part, lines in ((self.CURRENT, current), (self.REST, rest)) if lines}
        tree = balance_sheet(current_liabilities=[(short, 100.0), ("AccruedLiabilitiesCurrent", 150.0)],
                             other_liabilities=[(self.LONG, 900.0)], named_lines=named,
                             notes={"LeaseNote": note(*parts, ("FinanceLeaseLiability", 70.0))})
        return tree, values(tree, "short_term_debt") + values(tree, "long_term_debt")

    def test_each_part_leaves_the_line_that_holds_it(self):
        tree, debt = self.debt(("ShortTermBorrowings",), (self.LONG,))
        self.assertEqual(debt, [70.0, 860.0])
        (short,) = candidates(tree, "short_term_debt", PERIOD_END)
        self.assertEqual([(sign, fact.value / M) for sign, fact in short.parts], [(1, 100.0), (-1, 30.0)])
        self.assertIn("the filing says", short.reason)

    def test_a_part_in_a_line_that_is_not_debt_is_not_taken_out(self):
        self.assertEqual(self.debt(("AccruedLiabilitiesCurrent",), (self.LONG,))[1], [100.0, 860.0])

    def test_both_parts_in_one_line_leave_it(self):
        self.assertEqual(self.debt((self.LONG,), (self.LONG,))[1], [100.0, 830.0])

    def test_a_company_made_line_is_found_by_its_name(self):
        self.assertEqual(self.debt(("ShortTermDebtAndLoans",), (self.LONG,), short="exco:ShortTermDebtAndLoans")[1],
                         [70.0, 860.0])

    def test_an_unclear_name_keeps_the_whole_lease_in_the_line_whose_tag_includes_leases(self):
        for current, rest in ((None, None), (None, (self.LONG,)), (("ShortTermBorrowings",), None),
                              (("ShortTermBorrowings", "AccruedLiabilitiesCurrent"), (self.LONG,)),  # two lines
                              (("LiabilitiesCurrent",), (self.LONG,)),  # a total
                              (("OtherLiabilitiesCurrent",), (self.LONG,))):  # a line the balance sheet does not print
            self.assertEqual(self.debt(current, rest)[1], [100.0, 830.0], (current, rest))

    def test_a_part_with_no_amount_keeps_todays_reading(self):
        self.assertEqual(self.debt(("ShortTermBorrowings",), (self.LONG,), parts=((self.REST, 40.0),))[1],
                         [100.0, 830.0])

    def test_each_year_uses_its_own_name_and_amounts(self):
        now, before = PERIOD_END, PRIOR_END
        both = lambda a, b: {now: a, before: b}
        tree = make_tree({BS: [("ShortTermBorrowings", both(100, 80)), ("AccountsPayableCurrent", both(150, 150)),
                               ("LiabilitiesCurrent", both(250, 230)), (self.LONG, both(900, 700))]},
                         notes={"LeaseNote": [(self.CURRENT, both(30, 20), INSTANT), (self.REST, both(40, 10), INSTANT),
                                              ("FinanceLeaseLiability", both(70, 30), INSTANT)]},
                         named_lines={(self.CURRENT, now): ("ShortTermBorrowings",), (self.REST, now): (self.LONG,)})
        read = lambda period: [candidates(tree, field, period)[0].value / M
                               for field in ("short_term_debt", "long_term_debt")]
        self.assertEqual((read(now), read(before)), ([70, 860], [80, 670]))


class SecuritiesApartTests(unittest.TestCase):
    """What a balance sheet whose securities cannot be read whole still says: the clear lines and the unclear amounts."""

    OTHER_ASSETS = ("us-gaap:BalanceSheetLocationAxis", "us-gaap:OtherAssetsNoncurrentMember")
    SHORT = [("ShortTermInvestments", 50.0)]

    def apart(self, **sheet):
        tree = balance_sheet(current_assets=self.SHORT, **sheet)
        self.assertIs(resolved(tree, "marketable_securities").status, Status.GAP_AMBIGUOUS)
        found = securities_apart(tree, PERIOD_END)
        return found.clear.value / M, [(name, value / M, at_least) for name, value, at_least in found.unclear]

    def located(self, concept, amount):
        return (concept, None, {"duration": False, "members": {self.OTHER_ASSETS: amount}})

    def test_a_long_term_investment_line_is_named_with_its_printed_amount(self):
        clear, unclear = self.apart(other_assets=[("LongTermInvestments", 80.0)])
        self.assertEqual((clear, [part[1:] for part in unclear]), (50.0, [(80.0, False)]))

    def test_amounts_a_note_places_in_one_line_are_not_added_to_each_other(self):
        rows = [self.located("EquitySecuritiesFVNINoncurrent", 160.0), self.located("DebtSecuritiesAvailableForSale", 40.0)]
        clear, unclear = self.apart(notes={"SecuritiesNote": rows})
        self.assertEqual(clear, 50.0)
        self.assertEqual(unclear, [("securities a note places in other assets noncurrent", 160.0, True)])

    def test_an_amount_only_a_note_gives_is_named(self):
        clear, unclear = self.apart(notes={"FairValueNote": note(("AvailableForSaleSecuritiesDebtSecuritiesNoncurrent", 90.0))})
        self.assertEqual((clear, unclear), (50.0, [("non-current securities given only in a note", 90.0, True)]))

    def test_a_line_under_an_unlisted_tag_is_named_with_its_printed_amount(self):
        for tag in ("DebtSecuritiesHeldToMaturityAmortizedCostAfterAllowanceForCreditLoss", "EquitySecuritiesFvNi",
                    "DebtSecuritiesAvailableForSaleExcludingAccruedInterest", "exco:LongTermInvestmentsNet"):
            with self.subTest(tag=tag):
                clear, unclear = self.apart(other_assets=[(tag, 80.0)])
                self.assertEqual((clear, [part[1:] for part in unclear]), (50.0, [(80.0, False)]))

    def test_no_clear_line_counts_nothing(self):
        found = securities_apart(balance_sheet(other_assets=[("LongTermInvestments", 80.0)]), PERIOD_END)
        self.assertIsNone(found.clear)
        self.assertEqual([part[1] / M for part in found.unclear], [80.0])


class MarketableSecuritiesTests(unittest.TestCase):
    def test_collateral_of_derivatives_is_not_a_security_held(self):
        location = ("us-gaap:BalanceSheetLocationAxis", "us-gaap:OtherNoncurrentAssetsMember")
        tree = balance_sheet(current_assets=[("ShortTermInvestments", 50.0)],
                             notes={"HedgeNote": [("DerivativeCollateralObligationRightToReturnReclaimSecurities", None,
                                                   {"duration": False, "members": {location: 40.0}})]})
        self.assertEqual(values(tree, "marketable_securities"), [50.0])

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

    def test_a_current_asset_whose_tag_names_securities_outright_counts(self):
        for tag in ("DebtSecuritiesHeldToMaturityAmortizedCostAfterAllowanceForCreditLoss", "EquitySecuritiesFvNi",
                    "DebtSecuritiesAvailableForSaleExcludingAccruedInterest"):
            with self.subTest(tag=tag):
                tree = balance_sheet(current_assets=[("ShortTermInvestments", 50.0), (tag, 90.0)])
                self.assertEqual(values(tree, "marketable_securities"), [140.0])

    def test_a_current_asset_that_only_may_be_securities_is_a_gap(self):
        for tag in ("exco:SecuritiesAndOther", "EquitySecuritiesFvNiCost"):
            with self.subTest(tag=tag):
                self.assertIs(resolved(balance_sheet(current_assets=[(tag, 90.0)]), "marketable_securities").status,
                              Status.GAP_AMBIGUOUS)

    def test_an_asset_line_that_may_be_securities_makes_it_a_gap(self):
        tree = balance_sheet(other_assets=[("DebtSecuritiesHeldToMaturityAmortizedCostAfterAllowanceForCreditLoss", 90.0)])
        found = resolved(tree, "marketable_securities")
        self.assertIs(found.status, Status.GAP_AMBIGUOUS)
        self.assertIn("HeldToMaturity", found.reason)

    def test_lines_that_only_speak_of_securities_change_nothing(self):
        for line in ("CashCashEquivalentsAndShortTermInvestments", "RestrictedCashAndInvestmentsNoncurrent",
                     "SecuritiesPurchasedUnderAgreementsToResell", "SecuritiesBorrowed",
                     "EquitySecuritiesWithoutReadilyDeterminableFairValueAmount", "InvestmentsInAffiliates"):
            with self.subTest(line=line):
                tree = balance_sheet(current_assets=[("ShortTermInvestments", 50.0)], other_assets=[(line, 80.0)])
                self.assertEqual(values(tree, "marketable_securities"), [50.0])

    def test_an_unlisted_line_printed_as_nil_or_among_the_liabilities_changes_nothing(self):
        nil = balance_sheet(current_assets=[("ShortTermInvestments", 50.0)], other_assets=[("EquitySecuritiesFvNi", 0.0)])
        owed = balance_sheet(current_assets=[("ShortTermInvestments", 50.0)],
                             other_liabilities=[("exco:SecuritiesSoldNotYetPurchased", 80.0)])
        for tree in (nil, owed):
            self.assertEqual(values(tree, "marketable_securities"), [50.0])

    def test_a_total_over_the_securities_lines_is_not_one_more(self):
        parts = [("MarketableSecuritiesNoncurrent", 60.0), ("ShortTermInvestments", 20.0)]
        tree = balance_sheet(other_assets=parts + [("exco:TotalMarketableAndOtherSecurities", 80.0)],
                             extra_calcs=[("exco:TotalMarketableAndOtherSecurities", name, 1.0) for name, _ in parts])
        self.assertEqual(values(tree, "marketable_securities"), [80.0])

    def test_a_number_of_shares_in_a_note_is_not_an_amount_of_securities(self):
        location = ("us-gaap:BalanceSheetLocationAxis", "us-gaap:OtherNoncurrentAssetsMember")
        tree = balance_sheet(current_assets=[("ShortTermInvestments", 50.0)],
                             notes={"SecuritiesNote": [("exco:EquitySecuritiesHeldNumber", None,
                                                        {"duration": False, "unit": "shares", "members": {location: 7.0}})]})
        self.assertEqual(values(tree, "marketable_securities"), [50.0])

    def test_none_printed_is_not_reported(self):
        self.assertIs(resolved(balance_sheet(), "marketable_securities").status, Status.NOT_REPORTED)


if __name__ == "__main__":
    unittest.main()
