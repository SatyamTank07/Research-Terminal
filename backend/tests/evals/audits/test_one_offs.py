"""The one-off scorer on a made-up company: which label an item belongs to, which items taken out are right, and the normal
margin."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from evals.audits.labels import RAISED, load_labels
from evals.audits.matches import Held, load_matches, match_of, unmatched
from evals.audits.one_offs import (
    DUPLICATE,
    FEW,
    MIXED,
    NO_LABEL,
    RIGHT,
    UNDECIDED,
    WRONG,
    counted_labels,
    describe_margins,
    describe_scores,
    grade,
    too_few,
)
from tests.evals.audits.audit_fixtures import KEY, audit, held_by, item, label, matches


class TestMatching(unittest.TestCase):
    def test_code_decides_on_year_amount_and_a_telling_word(self):
        for one, name in ((item("Write-down of plant", 300), "Plant write-down"), (item("Write-down of plant", 301), "Plant write-down"),
                          (item("Write-down of plant", 320), None), (item("Write-down of plant", 300, year=2024), None),
                          (item("Impairment charge", 300), None), (item("Total loss on fire", 150, year=2024), "Warehouse fire")):
            match = match_of(one, KEY, matches())
            self.assertEqual(match and match.holds[0].label, name, one)
            self.assertTrue(match is None or (match.by_code and not match.user_checked))

    def test_two_labels_that_fit_are_left_to_a_reader(self):
        twin = replace(KEY, one_offs=(*KEY.one_offs, label("Plant closing", 300)))
        self.assertIsNone(match_of(item("Plant", 300), twin, matches()))

    def test_the_reader_wins_over_code(self):
        one = item("Plant write-down", 300)
        self.assertEqual(match_of(one, KEY, matches(held_by(one, "Yearly restructuring"))).holds[0].label, "Yearly restructuring")
        other = item("Impairment", 300)
        self.assertEqual(unmatched([one, other], KEY, matches()), [other])


class TestMatchesFile(unittest.TestCase):
    def _load(self, *items, rows=(), year=2025):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "matches.json"
            path.write_text(json.dumps([{"ticker": "ACME", "fiscal_year": year, "searched_tables": "x", "items": list(items),
                                         "rows": list(rows)}]), encoding="utf-8")
            return load_matches([KEY], path)["ACME FY2025"]

    def _item(self, *holds, **more):
        return {"fiscal_year": 2025, "item": "A", "amount": 300, "holds": list(holds or [{"label": "Plant write-down"}]),
                "reason": "why", "user_checked": False, **more}

    def _row(self, *holds, **more):
        return {"fiscal_year": 2025, "chunk_id": "c1", "row": "| Gains, net | 200 |", "amount": 200, "reason": "why",
                "holds": list(holds or [{"label": "Stake sale gain"}, {"label": "Plant write-down"}]), "user_checked": False, **more}

    def test_a_valid_file_is_read(self):
        held = self._load(self._item({"label": "Plant write-down", "amount": 100}, could_hold=["Large lawsuit"]), rows=[self._row()])
        match = held.items[(2025, "A", 300)]
        self.assertEqual((match.holds, match.could_hold), ((Held("Plant write-down", 100),), ("Large lawsuit",)))
        self.assertEqual((held.rows[0].amount, held.searched_tables), (200, "x"))

    def test_a_bad_file_is_refused(self):
        for why, entry in (("no label 'Weather'", self._item({"label": "Weather"})), ("more of", self._item({"label": "Large lawsuit", "amount": 999})),
                           ("no label 'Weather'", self._item(could_hold=["Weather"])), ("needs a text", self._item(reason=" ")),
                           ("true or false", self._item(user_checked="no"))):
            with self.assertRaisesRegex(ValueError, why):
                self._load(entry)
        for names in (["Plant write-down", "Northern plant"], ["Large lawsuit", "Large lawsuit"]):
            with self.assertRaisesRegex(ValueError, "one event twice"):
                self._load(self._item(*({"label": name} for name in names)))
        with self.assertRaisesRegex(ValueError, "matched twice"):
            self._load(self._item(), self._item())
        with self.assertRaisesRegex(ValueError, "do not add up"):
            self._load(rows=[self._row(amount=800)])
        with self.assertRaisesRegex(ValueError, "has no labels"):
            self._load(year=2024)

    def test_the_matches_in_git_fit_the_key_in_git(self):
        filings = load_labels()
        self.assertTrue(any(load_matches(filings)[filing.name].items for filing in filings))

    def test_no_file_means_nothing_is_matched(self):
        self.assertEqual(load_matches([KEY], Path("nowhere.json")), {"ACME FY2025": matches()})


class TestOneOffs(unittest.TestCase):
    def _grade(self, *pairs, **more):
        """Pairs of an item and the labels it holds."""
        return grade(KEY, audit(*(one for one, _ in pairs), **more), matches(*(held_by(one, *names) for one, names in pairs)))

    def _outcomes(self, *pairs):
        return [result.outcome for result in self._grade(*pairs).results]

    def test_each_event_counts_once_and_small_ones_do_not(self):
        self.assertEqual([l.name for l in counted_labels(KEY)], ["Northern plant", "Stake sale gain", "Tax ruling", "Warehouse fire"])

    def test_every_item_gets_one_outcome(self):
        self.assertEqual(self._outcomes(
            (item("A", 300), ["Plant write-down"]), (item("B", 250), ["Yearly restructuring"]), (item("C", 220), ["Large lawsuit"]),
            (item("D", 9), []), (item("E", 750), ["Stake sale gain", "Yearly restructuring"])),
            [RIGHT, WRONG, UNDECIDED, NO_LABEL, MIXED])

    def test_one_event_taken_out_twice_is_right_once(self):
        whole, part = (item("A", 300), ["Plant write-down"]), (item("B", 200), ["Northern plant"])
        self.assertEqual(self._outcomes(whole, (item("A again", 300), ["Plant write-down"])), [RIGHT, DUPLICATE])
        self.assertEqual(self._outcomes(whole, part), [RIGHT, DUPLICATE])
        self.assertEqual(self._outcomes(part, whole), [RIGHT, DUPLICATE])
        halves = [(item(name, 100), [("Northern plant", 100)]) for name in "AB"]
        self.assertEqual(self._outcomes(*halves), [RIGHT, RIGHT])
        self.assertEqual(self._outcomes(*halves, (item("C", 50), [("Northern plant", 50)])), [RIGHT, RIGHT, DUPLICATE])

    def test_the_whole_finds_its_parts_and_half_of_an_event_is_enough(self):
        for holds, found in ((["Plant write-down"], ["Northern plant"]), ([("Northern plant", 100)], ["Northern plant"]),
                             ([("Northern plant", 90)], []), (["Southern plant"], [])):
            score = self._grade((item("A", 1), holds))
            self.assertEqual([l.name for l in score.found], found, holds)
            self.assertEqual(len(score.found) + len(score.missed), 4)

    def test_parts_add_up_with_their_direction(self):
        key = replace(KEY, one_offs=(label("Settlements", 100), label("Loss A", 90, part_of="Settlements"), label("Loss B", 70, part_of="Settlements"),
                                     label("Gain", 60, effect=RAISED, part_of="Settlements")))

        def found(*names):
            items = [item(name, 1) for name in names]
            return bool(grade(key, audit(*items), matches(*(held_by(one, one.label) for one in items))).found)
        self.assertEqual([found("Gain"), found("Loss B"), found("Loss B", "Gain")], [False, True, False])

    def test_a_right_item_can_be_wrong_in_amount_direction_and_place(self):
        def errors(one, *names):
            return [error.split(":")[0] for error in self._grade((one, names)).results[0].errors]
        self.assertEqual(errors(item("A", 300), "Plant write-down"), [])
        self.assertEqual(errors(item("A", 306, "inflated", "net_income"), "Plant write-down"), ["wrong amount", "wrong direction", "wrong place"])
        self.assertEqual(errors(item("A", 500, "inflated"), "Stake sale gain"), ["wrong place"])
        self.assertEqual(errors(item("A", 400, "inflated", "net_income"), "Tax ruling"), [])
        self.assertEqual(errors(item("A", 200, "inflated", "net_income"), "Stake sale gain", "Plant write-down"), ["wrong place"])
        self.assertEqual(errors(item("A", 250), "Yearly restructuring"), [])  # the item itself is the error

    def test_a_place_the_auditor_calls_unknown_is_counted_apart_from_a_wrong_one(self):
        score = self._grade((item("A", 300, affects="place_unknown"), ["Plant write-down"]),
                            (item("B", 500, "inflated", "below_operating_income"), ["Stake sale gain"]))
        first, second = score.results
        self.assertEqual([error.split(":")[0] for error in first.errors], ["place unknown"])
        self.assertEqual((second.errors, first.tax_error, second.tax_error), ((), None, None))
        told = "\n".join(describe_scores([score]))
        self.assertIn("wrong amount, direction or place: 0 of 2", told)
        self.assertIn("left unknown: 1 of 2", told)

    def test_an_amount_before_tax_taken_from_net_income_is_told(self):
        stake, ruling = (item("A", 500, "inflated", "net_income"), ["Stake sale gain"]), (item("B", 400, "inflated", "net_income"), ["Tax ruling"])
        self.assertEqual([bool(r.tax_error) for r in self._grade(stake, ruling).results], [True, False])

    def test_the_normal_margin_of_the_key_counts_each_event_once(self):
        before, latest = self._grade().margins
        self.assertEqual((before.key, latest.key_reported), (21.5, 20.0))
        self.assertEqual((latest.key, latest.key_wide, latest.gap), (23.0, 24.0, 0.0))  # wide: only the unusual 100 of the lawsuit
        told = "\n".join(describe_margins(self._grade()))
        self.assertIn("FY2024: reported 20.0, key 21.5, Auditor 23.0, gap +1.5 points", told)
        self.assertIn("another reported margin, 19.0", "\n".join(describe_margins(self._grade(reported=19.0))))
        self.assertNotIn("another reported margin", told)
        self.assertIn("Auditor unknown", "\n".join(describe_margins(self._grade(margin=None))))

    def test_scores_show_their_counts(self):
        told = "\n".join(describe_scores([
            self._grade((item("A", 300, affects="net_income"), ["Plant write-down"]), (item("B", 9), [])),
            self._grade((item("B", 250), ["Yearly restructuring"]), (item("C", 220), ["Large lawsuit"]))]))
        for part in ("recall: 1 of 8", "all items: 1 of 4", "unlabelled items: 1 of 2", "1 right, 0 duplicate, 1 normal cost",
                     "1 debatable, 1 no label", "wrong amount, direction or place: 1 of 1"):
            self.assertIn(part, told)

    def test_few_labels_are_no_reliable_score(self):
        self.assertIn("2 filing(s) with 8 one-offs", too_few([self._grade()] * 2))
        self.assertIsNone(too_few([self._grade()] * (FEW // 4)))


if __name__ == "__main__":
    unittest.main()
