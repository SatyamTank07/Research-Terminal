"""Cash flow fields read by position: operating cash flow (the continuing subtotal when discontinued operations are
printed apart), the D&A / SBC / deferred-tax add-backs among operating adjustments, capex in investing activities."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.resolve import Status, resolve_filing
from app.agents.specialized.financial_auditor.context.tagged.roles import Source, candidates
from tests.financial_auditor.context.tagged.trees import M, PERIOD_END, make_tree

CF = "cash_flow"
OCF = "NetCashProvidedByUsedInOperatingActivities"
INVESTING = "NetCashProvidedByUsedInInvestingActivities"


def cash_flow(operating=(), investing=(), ocf=None, notes=None, extra_rows=(), extra_calcs=()):
    """Totals add up from their lines unless given (a broken calculation would gap the fields on it)."""
    ocf = 600.0 + sum(v for _, v in operating) if ocf is None else ocf
    parts = {c for _, c, _ in extra_calcs}
    investing_total = sum((-v if c.startswith("Payments") else v) for c, v in investing if c not in parts)
    rows = [("NetIncomeLoss", 600.0)] + [(c, v) for c, v in operating] + [(OCF, ocf)]
    rows += [(c, v) for c, v in investing] + [(INVESTING, investing_total)] + list(extra_rows)
    calcs = [(OCF, "NetIncomeLoss", 1.0)] + [(OCF, c, 1.0) for c, _ in operating]
    calcs += [(INVESTING, c, -1.0 if c.startswith("Payments") else 1.0) for c, _ in investing if c not in parts]
    return make_tree({CF: rows}, calcs + list(extra_calcs), notes=notes)


def values(tree, field):
    return [c.value / M for c in candidates(tree, field, PERIOD_END)]


class OperatingCashFlowTests(unittest.TestCase):
    def test_the_operating_activities_subtotal(self):
        self.assertEqual(values(cash_flow([("Depreciation", 400.0)]), "operating_cash_flow"), [1000.0])

    def test_the_continuing_subtotal_when_discontinued_operations_are_printed_apart(self):
        tree = make_tree({CF: [("NetCashProvidedByUsedInOperatingActivitiesContinuingOperations", 900.0),
                               ("CashProvidedByUsedInOperatingActivitiesDiscontinuedOperations", 50.0),
                               (OCF, 950.0)]},
                         [(OCF, "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations", 1.0),
                          (OCF, "CashProvidedByUsedInOperatingActivitiesDiscontinuedOperations", 1.0)])
        self.assertEqual(values(tree, "operating_cash_flow"), [900.0])


class DepreciationTests(unittest.TestCase):
    def test_two_add_back_lines_are_summed_and_lease_and_debt_amortization_left_out(self):
        tree = cash_flow([("Depreciation", 700.0), ("AmortizationOfIntangibleAssets", 300.0),
                          ("OperatingLeaseRightOfUseAssetAmortizationExpense", 50.0),
                          ("AmortizationOfDebtIssuanceCosts", 10.0), ("exco:AmortizationOfContractCosts", 20.0)])
        found = candidates(tree, "depreciation_amortization", PERIOD_END)
        self.assertEqual([c.value / M for c in found], [1000.0])
        self.assertIs(found[0].source, Source.SUM)

    def test_a_narrower_note_figure_is_never_chosen_over_the_add_back(self):
        tree = cash_flow([("DepreciationDepletionAndAmortization", 1000.0)],
                         notes={"PropertyNote": [("Depreciation", 700.0)]})
        self.assertEqual(values(tree, "depreciation_amortization"), [1000.0])
        result = resolve_filing(tree, [PERIOD_END])[("depreciation_amortization", PERIOD_END)]
        self.assertEqual((result.status, result.value / M), (Status.PICKED, 1000.0))

    def test_a_company_tag_at_the_add_back_position_is_a_company_tag_candidate(self):
        tree = cash_flow([("exco:DepreciationAmortizationAndOther", 1200.0)])
        found = candidates(tree, "depreciation_amortization", PERIOD_END)
        self.assertEqual([(c.value / M, c.source) for c in found], [(1200.0, Source.COMPANY_TAG)])

    def test_a_depreciation_word_outside_operating_activities_is_not_d_and_a(self):
        tree = cash_flow([("Depreciation", 700.0)],
                         extra_rows=[("exco:AccumulatedDepreciationTransferred", 40.0)])
        self.assertEqual(values(tree, "depreciation_amortization"), [700.0])


class CapexTests(unittest.TestCase):
    def test_gross_property_purchases_and_equipment_leased_to_others_before_sale_proceeds_positive(self):
        tree = cash_flow(investing=[("PaymentsToAcquirePropertyPlantAndEquipment", 400.0),
                                    ("PaymentsToAcquireEquipmentOnLease", 100.0),
                                    ("ProceedsFromSaleOfPropertyPlantAndEquipment", 50.0),
                                    ("PaymentsToAcquireBusinessesNetOfCashAcquired", 70.0)])
        self.assertEqual(values(tree, "capital_expenditures"), [500.0])

    def test_an_other_productive_assets_line_beside_the_property_line_is_another_investment(self):
        tree = cash_flow(investing=[("PaymentsToAcquirePropertyPlantAndEquipment", 400.0),
                                    ("PaymentsToAcquireOtherProductiveAssets", 40.0)])
        self.assertEqual(values(tree, "capital_expenditures"), [400.0])

    def test_an_other_productive_assets_line_alone_is_the_capex_line(self):
        tree = cash_flow(investing=[("PaymentsToAcquireOtherProductiveAssets", 40.0),
                                    ("PaymentsToAcquireBusinessesNetOfCashAcquired", 70.0)])
        self.assertEqual(values(tree, "capital_expenditures"), [40.0])

    def test_a_productive_assets_line_with_intangibles(self):
        tree = cash_flow(investing=[("PaymentsToAcquireProductiveAssets", 600.0)])
        self.assertEqual(values(tree, "capital_expenditures"), [600.0])

    def test_a_total_over_its_parts_is_counted_once(self):
        tree = cash_flow(investing=[("PaymentsToAcquireProductiveAssets", 600.0),
                                    ("PaymentsToAcquirePropertyPlantAndEquipment", 450.0),
                                    ("PaymentsToAcquireIntangibleAssets", 150.0)],
                         extra_calcs=[("PaymentsToAcquireProductiveAssets", "PaymentsToAcquirePropertyPlantAndEquipment", 1.0),
                                      ("PaymentsToAcquireProductiveAssets", "PaymentsToAcquireIntangibleAssets", 1.0)])
        self.assertEqual(values(tree, "capital_expenditures"), [600.0])


class StockCompensationTests(unittest.TestCase):
    def test_the_operating_add_back(self):
        tree = cash_flow([("ShareBasedCompensation", 120.0)],
                         notes={"SharePlans": [("AllocatedShareBasedCompensationExpense", 125.0)]})
        self.assertEqual(values(tree, "stock_based_compensation"), [120.0])

    def test_with_no_add_back_the_notes_pre_tax_expense(self):
        tree = cash_flow(notes={"SharePlans": [("AllocatedShareBasedCompensationExpense", 150.0),
                                               ("EmployeeServiceShareBasedCompensationTaxBenefitFromCompensationExpense", 30.0)]})
        self.assertEqual(values(tree, "stock_based_compensation"), [150.0])

    def test_an_after_tax_only_figure_is_not_used(self):
        tree = cash_flow(notes={"SharePlans": [("exco:AfterTaxCompensationExpenseForStockOptions", 65.0)]})
        self.assertEqual(values(tree, "stock_based_compensation"), [])
        result = resolve_filing(tree, [PERIOD_END])[("stock_based_compensation", PERIOD_END)]
        self.assertIs(result.status, Status.GAP_NO_TAG)


class DeferredTaxTests(unittest.TestCase):
    def test_the_operating_add_back_not_a_working_capital_change(self):
        tree = cash_flow([("DeferredIncomeTaxExpenseBenefit", -50.0),
                          ("IncreaseDecreaseInPrepaidDeferredExpenseAndOtherAssets", 20.0)])
        self.assertEqual(values(tree, "deferred_income_taxes"), [-50.0])


if __name__ == "__main__":
    unittest.main()
