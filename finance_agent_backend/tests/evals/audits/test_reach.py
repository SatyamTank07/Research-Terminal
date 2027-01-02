"""Whether a labelled one-off is on the Auditor's list: itself, or inside a larger amount that is known to hold it."""

import unittest

from app.agents.specialized.financial_auditor.modules.earnings_normalization.candidates import CandidateYear, OneOffCandidate
from evals.audits.matches import NO_MATCHES, FilingMatches, Held, Row
from evals.audits.reach import where_listed
from tests.evals.audits.audit_fixtures import KEY


def row(amount, year=2025):
    return OneOffCandidate("c1", "Row", "row", {year: CandidateYear(amount, "c1")})


class TestWhereListed(unittest.TestCase):
    def where(self, name, *rows, year=2025, matches=NO_MATCHES):
        return where_listed(KEY.one_off(year, name), KEY, matches, rows)

    def test_the_amount_itself_in_its_own_year(self):
        self.assertEqual(self.where("Plant write-down", row(300)), "itself")
        self.assertEqual(self.where("Plant write-down", row(300, year=2024)), "")

    def test_inside_a_whole_of_the_answer_key(self):
        self.assertEqual(self.where("Northern plant", row(300)), "in 'Plant write-down', 300")

    def test_inside_a_row_that_a_reader_matched(self):
        held = Row(2025, "c1", "| Other gains | 900 |", 900, (Held("Stake sale gain"), Held("Tax ruling")), "why", True)
        self.assertEqual(self.where("Stake sale gain", row(900), matches=FilingMatches({}, (held,))), "in '| Other gains | 900 |', 900")
        self.assertEqual(self.where("Stake sale gain", row(900)), "")


if __name__ == "__main__":
    unittest.main()
