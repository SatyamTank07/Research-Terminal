"""The tagged-extraction rules generalize: no rule file names a company we evaluate on, by ticker or by name."""

import re
import unittest
from pathlib import Path

from evals.ingest_eval_set import DEV_SET, EVAL_SET, HOLDOUT, NO_OPERATING_LINE_CHECK

BACKEND = Path(__file__).resolve().parents[4]
TAGGED = BACKEND / "app/agents/specialized/financial_auditor/context/tagged"
RULE_FILES = sorted(TAGGED.glob("*.py")) + sorted(TAGGED.glob("*.j2")) + [BACKEND / "app/services/statement_tree.py"]


def _companies():
    for companies in (EVAL_SET, DEV_SET, HOLDOUT, NO_OPERATING_LINE_CHECK):
        for ticker, description in companies.items():
            yield ticker
            name = description.split(" (")[0].strip()
            if name and name != ticker:
                yield name


class NoCompanyRulesTests(unittest.TestCase):
    def test_rule_files_exist(self):
        self.assertTrue(any(path.name == "fields.py" for path in RULE_FILES))
        self.assertTrue(any(path.name == "decide.j2" for path in RULE_FILES))

    def test_no_rule_file_names_a_company(self):
        hits = []
        for path in RULE_FILES:
            text = path.read_text(encoding="utf-8")
            for word in set(_companies()):
                if re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", text):
                    hits.append(f"{path.name}: {word}")
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
