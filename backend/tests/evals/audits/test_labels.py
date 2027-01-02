"""The audit answer key: what a label file must hold, and that the one in git holds it."""

import json
import tempfile
import unittest
from pathlib import Path

from app.agents.specialized.business_strategist import FilingChunk
from app.agents.specialized.financial_auditor.modules.statement_integrity.verify import cites_figure
from evals.audits.labels import DEBATABLE, EXPLAINED, NOTHING_UNUSUAL, QUESTIONS, WARNING, load_labels, misplaced_quotes

QUOTE = {"chunk_id": "c1", "item": "Item 8", "quote": "| Plant write-down | 300 |"}
BASE = {"fiscal_year": 2025, "revenue": 10000, "operating_income": 2000, "operating_income_derived": None, "pretax_income": 1900,
        "income_tax": 400, "net_income": 1500, "quotes": [QUOTE]}


def one_off(name="Plant write-down", **more):
    return {"name": name, "fiscal_year": 2025, "verdict": "one-off", "amount": 300, "effect": "lowered", "place": "operating income",
            "basis": "before tax", "small": False, "covers": "the plant", "quotes": [QUOTE], "reason": "why", "user_checked": True, **more}


def flag(question, verdict=NOTHING_UNUSUAL, **more):
    return {"question": question, "verdict": verdict, "line": "present", "figures": {}, "quotes": [QUOTE], "reason": "why",
            "user_checked": True, **more}


def filing(*one_offs, flags=None, **more):
    return {"ticker": "ACME", "fiscal_year": 2025, "base": [BASE], "one_offs": list(one_offs),
            "flags": flags or [flag(question) for question in QUESTIONS], **more}


class TestLabels(unittest.TestCase):
    def _load(self, *filings):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labels.json"
            path.write_text(json.dumps(filings), encoding="utf-8")
            return load_labels(path)

    def _refused(self, why, *filings):
        with self.assertRaisesRegex(ValueError, why):
            self._load(*filings)

    def test_the_key_in_git_is_valid_and_its_quotes_print_the_amounts(self):
        for held in load_labels():
            for label in held.one_offs:
                if label.amount_calculation is None:
                    self.assertTrue(any(cites_figure(label.amount, quote.quote) for quote in label.quotes), (held.name, label.key))

    def test_a_valid_file_is_read(self):
        part = one_off("Line A", amount=250, part_of="Plant write-down")
        held, = self._load(filing(one_off(), part, one_off("Machine", amount=200, part_of="Line A")))
        whole, line, machine = held.one_offs
        self.assertEqual(held.wholes(machine), [line, whole])
        self.assertEqual(held.parts(whole), [line, machine])
        self.assertEqual((whole.signed, held.year(2025).revenue, held.year(2024)), (-300, 10000, None))

    def test_a_filing_may_hold_flags_only(self):
        held, = self._load({**filing(), "base": []})
        self.assertEqual(held.one_offs, ())

    def test_names_years_and_words_are_plain(self):
        self._refused("one name and year", filing(one_off(), one_off()))
        self._refused("labelled twice", filing(), filing())
        self._refused("no base figures", filing(one_off(fiscal_year=2024)))
        self._refused("unknown verdict", filing(one_off(verdict="odd")))
        self._refused("unknown verdict", filing(one_off(place="somewhere")))
        self._refused("amount is positive", filing(one_off(amount=-300)))

    def test_the_unusual_amount_covers_the_one_offs_inside(self):
        def whole(unusual):
            return one_off("Write-downs", amount=500, verdict=DEBATABLE, unusual_amount=unusual, debatable_why="larger than before")
        part = one_off(amount=300, part_of="Write-downs")
        self._load(filing(whole(300), part))
        for unusual in (299, 501):
            self._refused("unusual amount", filing(whole(unusual), part))

    def test_a_part_names_another_label_of_its_year(self):
        self._refused("part_of", filing(one_off(part_of="unheard of")))
        self._refused("part_of", filing(one_off(part_of="Plant write-down")))
        self._refused("part_of", filing(one_off("A", part_of="B"), one_off("B", part_of="A")))

    def test_small_is_measured(self):
        self._refused("small means", filing(one_off(small=True)))
        self._load(filing(one_off(amount=99, small=True)))
        self._load(filing(one_off(amount=99, place="tax", small=False)))  # 6.6% of net income

    def test_debatable_says_why_and_only_then(self):
        self._refused("says why", filing(one_off(verdict=DEBATABLE)))
        self._refused("says why", filing(one_off(debatable_why="so")))
        self._load(filing(one_off(verdict=DEBATABLE, debatable_why="so")))

    def test_every_question_is_answered_once(self):
        self._refused("each once", filing(flags=[flag("cash")]))
        self._refused("each once", filing(flags=[flag("cash"), *(flag(q) for q in QUESTIONS)]))
        self._refused("unknown verdict", filing(flags=[flag("cash", "odd"), flag("inventory"), flag("receivables")]))
        self._refused("no warning", filing(flags=[flag("cash"), flag("inventory", WARNING, line="none"), flag("receivables")]))
        self._load(filing(flags=[flag("cash", EXPLAINED), flag("inventory", line="none"), flag("receivables", WARNING)]))

    def test_every_label_has_proof_and_a_plain_user_check(self):
        self._refused("a reason and a quote", filing(one_off(quotes=[])))
        self._refused("true or false", filing(one_off(user_checked="yes")))

    def test_a_quote_that_left_its_chunk_is_named(self):
        def stored(item="Item 8", content="x\n| Plant  write-down | 300 |\ny"):
            return [FilingChunk(chunk_id="c1", chunk_index=1, chunk_type="table", item=item, content=content)]
        held, = self._load(filing(one_off()))
        self.assertEqual(misplaced_quotes(held, stored()), [])
        for wrong in (stored(item="Item 7"), stored(content="Something else."), []):
            self.assertEqual(len(misplaced_quotes(held, wrong)), 5)  # the base, the one-off and three flags


if __name__ == "__main__":
    unittest.main()
