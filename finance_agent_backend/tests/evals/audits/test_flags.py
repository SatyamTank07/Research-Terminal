"""Which of the Auditor's warnings are right, and that every finding code is mapped."""

import re
import unittest
from dataclasses import replace
from pathlib import Path

from app.agents.specialized.financial_auditor import agent_financial_auditor
from evals.audits.flags import (
    FALSE_ALARM,
    MISSED_WARNING,
    NOT_SCORED,
    OTHER_CODES,
    RIGHT_WARNING,
    RIGHTLY_SILENT,
    RULES,
    describe_flag,
    describe_flag_scores,
    grade_flags,
)
from evals.audits.labels import CASH, DEBATABLE, INVENTORY, RECEIVABLES
from tests.evals.audits.audit_fixtures import KEY, audit, finding, flag


class TestFlags(unittest.TestCase):
    def _outcomes(self, *findings, key=KEY):
        return {result.label.question: result.outcome for result in grade_flags(key, audit(findings=findings))}

    def test_each_question_gets_one_outcome(self):
        silent = self._outcomes()
        self.assertEqual(silent, {RECEIVABLES: RIGHTLY_SILENT, INVENTORY: MISSED_WARNING, CASH: RIGHTLY_SILENT})
        warned = self._outcomes(finding("RECEIVABLES_DIVERGENCE"), finding("INVENTORY_ACCUMULATION"), finding("HIGH_ACCRUALS"),
                                finding("CHRONIC_ACCRUAL_DEFICIT"))
        self.assertEqual(warned, {RECEIVABLES: FALSE_ALARM, INVENTORY: RIGHT_WARNING, CASH: FALSE_ALARM})
        unclear = replace(KEY, flags=(flag(CASH, DEBATABLE),))
        self.assertEqual(self._outcomes(finding("HIGH_ACCRUALS"), key=unclear), {CASH: NOT_SCORED})

    def test_only_the_latest_year_counts(self):
        self.assertEqual(self._outcomes(finding("RECEIVABLES_DIVERGENCE", year=2024))[RECEIVABLES], RIGHTLY_SILENT)

    def test_one_code_can_answer_two_questions(self):
        for metric, warned, silent in (("dso_change_pct", RECEIVABLES, CASH), ("dio_change_pct", INVENTORY, RECEIVABLES)):
            told = self._outcomes(finding("WORKING_CAPITAL_DETERIORATION", metric))
            self.assertIn(told[warned], (FALSE_ALARM, RIGHT_WARNING))
            self.assertEqual(told[silent], RIGHTLY_SILENT)

    def test_every_finding_code_of_the_auditor_is_placed(self):
        source = Path(agent_financial_auditor.__file__).parent
        codes = {code for path in source.rglob("*.py") for code in
                 re.findall(r'(?:add_finding\(\s*findings,\s*|\bcode=)"([A-Z_]+)"', path.read_text(encoding="utf-8"))}
        self.assertEqual(codes, {rule.code for rule in RULES} | OTHER_CODES)

    def test_a_wrong_flag_names_its_rule_and_limit(self):
        alarm, missed, _ = grade_flags(KEY, audit(findings=[finding("RECEIVABLES_DIVERGENCE", "gap", value=99.5)]))
        told = "\n".join(describe_flag(alarm))
        for part in ("FALSE ALARM: receivables (key: explained)", "receivables reason", "RECEIVABLES_DIVERGENCE", "15 points faster", "gap = 99.5"):
            self.assertIn(part, told)
        self.assertIn("INVENTORY_ACCUMULATION stayed silent", "\n".join(describe_flag(missed)))

    def test_scores_show_their_counts(self):
        told = "\n".join(describe_flag_scores(grade_flags(KEY, audit(findings=[finding("HIGH_ACCRUALS")]))))
        for part in ("0 right warning, 1 false alarm, 1 missed warning, 1 rightly silent", "0 of 1 are right", "0 of 1 were given"):
            self.assertIn(part, told)


if __name__ == "__main__":
    unittest.main()
