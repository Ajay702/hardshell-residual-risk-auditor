import unittest

from qi_audit.attack import BM25, terms
from qi_audit.auditor import Auditor, Params
from qi_audit.baseline import detect, shift_dates, substitute
from qi_audit.candidates import Candidate
from qi_audit.coref import cluster
from qi_audit.generalize import band, ladder
from qi_audit.model import Logistic
from qi_audit.population import Population
from qi_audit.release import Edit, Released
from qi_audit.scorer import Masked, entity_recall, mention_masked, token_precision
from qi_audit.stats import bootstrap, wilson
from qi_audit.tab import Doc, Entity


def make_doc(text, mentions, annotators=("a1",)):
    """mentions: list of (entity_id, surface, identifier_type, entity_type)."""
    ents = {}
    for ann in annotators:
        pos = {}
        for eid, surface, itype, etype in mentions:
            start = text.index(surface, pos.get(surface, 0))
            pos[surface] = start + 1
            key = f"{ann}_{eid}"
            ent = ents.setdefault(key, Entity(key, ann, etype, is_direct=itype == "DIRECT"))
            ent.mentions.append((start, start + len(surface)))
            ent.mention_needs_mask.append(itype != "NO_MASK")
    return Doc("d1", text, "test", {}, ents)


TEXT = ("The applicant, Mr Galip Yalman, a nurse from Sinop, sued the Sinop Assize Court on 29 November 1996. "
        "Later the Sinop Assize Court and Mr Yalman met again in Sinop.")


class ReleaseTests(unittest.TestCase):
    def test_edits_rebuild_text_and_keep_original_offsets(self):
        r = Released(TEXT)
        s = TEXT.index("Galip Yalman")
        self.assertTrue(r.add(Edit(s, s + 12, "Person 1", "baseline", "PERSON")))
        self.assertFalse(r.add(Edit(s + 3, s + 5, "x", "auditor")))  # overlapping edits are refused
        self.assertIn("Mr Person 1, a nurse", r.text)
        self.assertEqual(r.spans, [(s, s + 12)])
        self.assertEqual("".join(t for t, _ in r.segments()), r.text)


class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.doc = make_doc(TEXT, [
            ("e1", "Mr Galip Yalman", "DIRECT", "PERSON"),
            ("e1", "Mr Yalman", "DIRECT", "PERSON"),
            ("e2", "Sinop Assize Court", "QUASI", "ORG"),
            ("e2", "Sinop Assize Court", "QUASI", "ORG"),
            ("e3", "29 November 1996", "QUASI", "DATETIME"),
            ("e4", "nurse", "QUASI", "DEM"),
        ])

    def test_gold_as_prediction_has_full_recall(self):
        gold = {"d1": Masked(self.doc.gold_spans())}
        self.assertEqual(entity_recall([self.doc], gold, True, True), 1.0)
        self.assertEqual(token_precision([self.doc], gold), 1.0)

    def test_entity_needs_every_mention(self):
        first = TEXT.index("Sinop Assize Court")
        spans = [sp for sp in self.doc.gold_spans() if sp[0] != first]
        out = {"d1": Masked(spans)}
        self.assertLess(entity_recall([self.doc], out, False, True), 1.0)
        self.assertEqual(entity_recall([self.doc], out, True, False), 1.0)

    def test_titles_and_articles_can_stay_unmasked(self):
        s = TEXT.index("Galip Yalman")
        m = Masked([(s, s + len("Galip Yalman"))])
        self.assertTrue(mention_masked(TEXT, m, s - 3, s + 12))  # "Mr " is ignorable

    def test_overmasking_lowers_precision(self):
        out = {"d1": Masked(self.doc.gold_spans() + [(0, 3)])}  # also masks "The"
        self.assertLess(token_precision([self.doc], out), 1.0)


class BaselineTests(unittest.TestCase):
    def test_date_shift_is_fixed_offset(self):
        self.assertEqual(shift_dates("29 November 1996"), "3 January 1998")
        self.assertEqual(shift_dates("1989"), "1990")

    def test_detects_names_codes_dates(self):
        text = "Application no. 36110/97 by Mr Galip Yalman, lodged on 29 November 1996."
        kinds = {k for _, _, k in detect(text, [])}
        self.assertEqual(kinds, {"CODE", "PERSON", "DATE"})

    def test_stand_ins_are_consistent(self):
        rel = substitute(TEXT, [])
        self.assertEqual(rel.text.count("Person 1"), 2)  # 'Mr Galip Yalman' and 'Mr Yalman'


class CorefTests(unittest.TestCase):
    def test_every_mention_of_an_entity_is_reached(self):
        rel = Released(TEXT)
        s = TEXT.index("Sinop Assize Court")
        clusters = cluster(TEXT, [Candidate(s, s + 18, "ORG", "ner:ORG")], rel)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(len(clusters[0].mentions), 2)  # the second mention was found by propagation

    def test_short_name_joins_long_name(self):
        text = "The Istanbul State Security Court convicted him. The State Security Court sat again."
        a = text.index("Istanbul State Security Court")
        b = text.index("State Security Court sat")
        cl = cluster(text, [Candidate(a, a + 29, "ORG", "ner:ORG"), Candidate(b, b + 20, "ORG", "ner:ORG")],
                     Released(text))
        self.assertEqual(len(cl), 1)

    def test_people_cluster_by_surname(self):
        text = "Mary Hazel Lowe sued. Mrs Lowe lost."
        a, b = text.index("Mary"), text.index("Lowe lost")
        cl = cluster(text, [Candidate(a, a + 15, "PERSON", "ner:PERSON"), Candidate(b, b + 4, "PERSON", "ner:PERSON")],
                     Released(text))
        self.assertEqual(len(cl), 1)


class GeneralizeTests(unittest.TestCase):
    def setUp(self):
        self.pop = Population([
            "against the Republic of Turkey. He lived in Ankara near the assize court.",
            "against the Republic of Turkey. The Ankara court, a martial law court.",
            "against the Republic of Turkey. Ankara again.",
            "against the Kingdom of Sweden. Stockholm. Jerusalem was mentioned.",
        ])

    def test_date_hierarchy(self):
        r = ladder("DATE", "12 May", self.pop, None)
        self.assertEqual([x[1] for x in r], ["May", "[date]"])

    def test_money_band(self):
        self.assertEqual(band(775_000), (500_000, 1_000_000))
        r = ladder("MONEY", "SEK 775,000", self.pop, None)
        self.assertEqual(r[0][1], "SEK 500,000–1,000,000")
        self.assertEqual(r[-1][1], "[amount]")

    def test_place_needs_corpus_evidence_for_region(self):
        self.assertEqual(ladder("PLACE", "Ankara", self.pop, "Turkey")[0][1], "a place in Turkey")
        self.assertEqual(ladder("PLACE", "Jerusalem", self.pop, "Turkey")[0][1], "[place]")

    def test_org_keeps_ordinary_tail(self):
        r = ladder("ORG", "Erzincan Martial Law Court", self.pop, "Turkey")
        self.assertEqual(r[0][1], "Martial Law Court")
        self.assertEqual(r[-1][1], "[organisation]")


class AuditorTests(unittest.TestCase):
    def test_decide_respects_threshold_and_covers_all_mentions(self):
        pop = Population([TEXT] + [f"An unrelated case number {i} about a court." for i in range(30)])
        model = Logistic({"bias": -4.0, "kind=ORG": 6.0})  # organisations risky, nothing else
        aud = Auditor(model, {}, Params(tau=0.5, tau_low=0.4, k=3, budget=1e9))
        rel = substitute(TEXT, [])
        rep = aud.decide(aud.analyse("d1", TEXT, rel, [], pop))
        orgs = [e for e in rep.released.edits if e.source == "auditor"]
        self.assertTrue(orgs and all(e.kind == "ORG" for e in orgs))
        self.assertEqual(sum(TEXT[e.start:e.end] == "Sinop Assize Court" for e in orgs), 2)
        self.assertLessEqual(rep.exposure_after, rep.exposure_before)


class AttackAndStatsTests(unittest.TestCase):
    def test_bm25_finds_the_matching_record(self):
        idx = BM25({"a": terms("Sinop Assize Court nurse 1996"), "b": terms("Warsaw Regional Court teacher 2003")})
        self.assertEqual(idx.rank_of(terms("a nurse sued the Sinop court"), "a"), 1)
        self.assertEqual(idx.rank_of(terms("a nurse sued the Sinop court"), "b"), 2)

    def test_wilson_and_bootstrap(self):
        lo, hi = wilson(0, 50)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)
        ci = bootstrap(list("abcdefghij"), lambda s: sum(x < "f" for x in s) / len(s), n=300)
        self.assertLessEqual(ci[0], 0.5)
        self.assertGreaterEqual(ci[1], 0.5)


if __name__ == "__main__":
    unittest.main()
