"""Checks against the real TAB files in data/tab."""
import json
import unittest

from qi_audit.scorer import Masked, entity_recall, evaluate, token_precision
from qi_audit.tab import ROOT, load_split


class TabDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = load_split("test")

    def test_split_sizes(self):
        self.assertEqual(len(self.docs), 127)
        self.assertEqual(sum(len(d.annotators) for d in self.docs), 555)

    def test_offsets_match_span_text(self):
        raw = json.loads((ROOT / "data" / "tab" / "echr_test.json").read_text())
        for r in raw[:20]:
            for ann in r["annotations"].values():
                for m in ann["entity_mentions"]:
                    self.assertEqual(r["text"][m["start_offset"]:m["end_offset"]], m["span_text"])

    def test_gold_as_prediction(self):
        gold = {d.doc_id: Masked(d.gold_spans()) for d in self.docs}
        self.assertEqual(entity_recall(self.docs, gold, True, False), 1.0)
        self.assertEqual(entity_recall(self.docs, gold, False, True), 1.0)
        # TAB's official evaluation.py reports 0.735 for the same input.
        self.assertAlmostEqual(token_precision(self.docs, gold), 0.735, places=3)

    def test_port_agrees_with_official_scorer(self):
        p = ROOT / "results" / "official_test.json"
        if not p.exists():
            self.skipTest("official scorer was not run (needs TAB_EVAL_PYTHON)")
        rec = json.loads(p.read_text())
        spans = {n: json.loads((ROOT / "results" / "spans" / f"{n}_test.json").read_text())
                 for n in ("baseline", "auditor")}
        for name, out in spans.items():
            port = evaluate(self.docs, {k: Masked(v) for k, v in out.items()})
            official = rec["official"][f"{name}_test"]
            for key in ("recall_direct_entities", "recall_quasi_entities", "token_recall", "token_precision"):
                self.assertAlmostEqual(port[key], official[key], delta=0.002, msg=f"{name} {key}")


if __name__ == "__main__":
    unittest.main()
