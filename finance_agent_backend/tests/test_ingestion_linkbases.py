"""A filing's calculation and presentation linkbases (app/services/ingestion/linkbases.py). No download in tests."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.services.ingestion import linkbases
from app.services.ingestion.linkbases import _concept, filing_cik, parse_linkbase, stored_linkbases

CAL = b"""<?xml version="1.0" encoding="utf-8"?>
<link:linkbase xmlns:link="http://www.xbrl.org/2003/linkbase" xmlns:xlink="http://www.w3.org/1999/xlink">
 <link:calculationLink xlink:type="extended" xlink:role="http://example.com/role/CONSOLIDATEDSTATEMENTSOFOPERATIONS">
  <link:loc xlink:type="locator" xlink:href="exco-20311231.xsd#us-gaap_GrossProfit" xlink:label="loc_gp"/>
  <link:loc xlink:type="locator" xlink:href="exco-20311231.xsd#us-gaap_Revenues" xlink:label="loc_rev"/>
  <link:loc xlink:type="locator" xlink:href="exco-20311231.xsd#us-gaap_CostOfRevenue" xlink:label="loc_cost"/>
  <link:calculationArc xlink:type="arc" xlink:from="loc_gp" xlink:to="loc_rev" weight="1.0" order="1"/>
  <link:calculationArc xlink:type="arc" xlink:from="loc_gp" xlink:to="loc_cost" weight="-1.0" order="2"/>
 </link:calculationLink>
</link:linkbase>"""

PRE = b"""<?xml version="1.0" encoding="utf-8"?>
<link:linkbase xmlns:link="http://www.xbrl.org/2003/linkbase" xmlns:xlink="http://www.w3.org/1999/xlink">
 <link:presentationLink xlink:type="extended" xlink:role="http://example.com/role/CONSOLIDATEDBALANCESHEETS">
  <link:loc xlink:type="locator" xlink:href="exco-20311231.xsd#us-gaap_AssetsAbstract" xlink:label="a"/>
  <link:loc xlink:type="locator" xlink:href="exco-20311231.xsd#us-gaap_Assets" xlink:label="b"/>
  <link:presentationArc xlink:type="arc" xlink:from="a" xlink:to="b" order="3"
    preferredLabel="http://www.xbrl.org/2003/role/totalLabel"/>
 </link:presentationLink>
</link:linkbase>"""


class ParseTests(unittest.TestCase):
    def test_calculation_arcs_keep_role_weights_and_order(self):
        arcs = parse_linkbase(CAL, "calculation")
        self.assertEqual([(a.parent, a.child, a.weight, a.order) for a in arcs],
                         [("us-gaap:GrossProfit", "us-gaap:Revenues", 1.0, 1.0),
                          ("us-gaap:GrossProfit", "us-gaap:CostOfRevenue", -1.0, 2.0)])
        self.assertTrue(arcs[0].role.endswith("CONSOLIDATEDSTATEMENTSOFOPERATIONS"))
        self.assertIsNone(arcs[0].preferred_label)

    def test_presentation_arcs_keep_the_preferred_label(self):
        (arc,) = parse_linkbase(PRE, "presentation")
        self.assertEqual((arc.parent, arc.child, arc.order, arc.weight), ("us-gaap:AssetsAbstract", "us-gaap:Assets", 3.0, None))
        self.assertTrue(arc.preferred_label.endswith("totalLabel"))

    def test_concepts_come_from_the_locator_fragment(self):
        self.assertEqual(_concept("aapl-20250927.xsd#aapl_ProductsMember"), "aapl:ProductsMember")
        self.assertEqual(_concept("https://xbrl.fasb.org/us-gaap/2025/elts/us-gaap-2025.xsd#us-gaap_Assets"), "us-gaap:Assets")

    def test_the_cik_is_read_from_the_filing(self):
        html = '<ix:nonNumeric name="dei:EntityCentralIndexKey" contextRef="c1">0000320193</ix:nonNumeric>'
        self.assertEqual(filing_cik(html), 320193)
        self.assertIsNone(filing_cik("<p>no tags</p>"))


class StoredFilesTests(unittest.TestCase):
    def test_stored_files_need_no_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "exco-20311231_cal.xml").write_bytes(CAL)
            (Path(tmp) / "exco-20311231_pre.xml").write_bytes(PRE)
            self.assertEqual(set(stored_linkbases(Path(tmp), "exco-20311231")), {"calculation", "presentation"})

    def test_a_schema_holding_both_linkbases_is_used_when_the_separate_files_are_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "exco-20311231.xsd").write_bytes(CAL)
            files = stored_linkbases(Path(tmp), "exco-20311231")
            self.assertEqual(set(files), {"calculation", "presentation"})
            self.assertTrue(all(path.suffix == ".xsd" for path in files.values()))

    def test_the_accession_is_the_original_10k_not_an_amendment_reusing_the_document_name(self):
        recent = {"accessionNumber": ["A-amend", "A-orig"], "primaryDocument": ["exco-20311231.htm"] * 2,
                  "form": ["10-K/A", "10-K"]}
        reply = SimpleNamespace(json=lambda: {"filings": {"recent": recent, "files": []}}, raise_for_status=lambda: None)
        with patch.object(linkbases.requests, "get", return_value=reply), patch.object(linkbases, "PAUSE_SECONDS", 0):
            self.assertEqual(linkbases.find_accession(1, "exco-20311231.htm", "agent"), "A-orig")

    def test_a_needed_download_without_a_user_agent_stops(self):
        with patch.object(linkbases.requests, "get") as get:
            with self.assertRaises(SystemExit):
                linkbases.find_accession(320193, "aapl-20250927.htm", None)
            get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
