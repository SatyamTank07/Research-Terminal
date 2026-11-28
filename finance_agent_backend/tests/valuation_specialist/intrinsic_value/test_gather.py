"""intrinsic_value gather: which cash flows are valued and what the bridge reads."""

import unittest
from datetime import date

from app.agents.specialized.valuation_specialist.modules.intrinsic_value.gather import gather_intrinsic_value_inputs
from tests.forecast_fixtures import make_aapl_audit, make_forecast_output
from tests.valuation_fixtures import make_market


class TestIntrinsicValueGather(unittest.TestCase):
    def test_forecast_cash_flows_are_valued_as_projected(self):
        audit = make_aapl_audit()
        forecast = make_forecast_output("AAPL", 2025, audit=audit)
        inputs = gather_intrinsic_value_inputs(audit, forecast, make_market(), date(2026, 10, 11), "2025-09-27")
        self.assertEqual(inputs.projected_fcfs, list(forecast.projected_fcfs))
        self.assertEqual(inputs.balance_sheet_date, date(2025, 9, 27))
        self.assertIs(inputs.final_year, forecast.forecast_schedule[-1])

    def test_forecast_without_cash_flows_is_an_error(self):
        audit = make_aapl_audit()
        forecast = make_forecast_output("AAPL", 2025, audit=audit).model_copy(update={"projected_fcfs": []})
        with self.assertRaisesRegex(ValueError, "no projected cash flows"):
            gather_intrinsic_value_inputs(audit, forecast, make_market(), date(2026, 10, 11), None)


if __name__ == "__main__":
    unittest.main()
