"""End-to-end evaluation. Tunes on dev only, then runs once on the held-out test split.

    python3 -m qi_audit.evaluate            # full run, writes results/
    python3 -m qi_audit.evaluate --quick    # 20 test documents, small grid (for check.sh)

Writes results/results.json (metrics, CIs, misses, tuning grid), results/model.json
(trained auditor), results/cases.json (every test case, for the dashboard) and
results/spans/*.json (masked spans in TAB's {doc_id: [[start, end], ...]} format).
If TAB_EVAL_PYTHON points at a Python with spaCy, TAB's official evaluation.py
scores the same span files and results/official_test.json records both scorers.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time

from .attack import BM25, attack, evidence, register, terms
from .auditor import Auditor, Params
from .model import Logistic
from .pipeline import analyse_all, fit_dev, prepare
from .population import Population
from .release import Edit, Released
from .scorer import Masked, entity_masked, entity_recall, evaluate, token_precision
from .stats import bootstrap, ratio_stat, wilson
from .tab import ROOT
from .text import merge_spans

RESULTS = ROOT / "results"
PRECISION_FLOOR = 0.75  # TAB's own annotators agree with each other at 0.75 on dev
GRID = dict(tau=[0.3, 0.4, 0.5, 0.6], tau_low=[0.05, 0.1, 0.2], k=[3, 5, 10], budget=[0, 3, 6, 12, 24, 1e9])
QUICK_GRID = dict(tau=[0.4], tau_low=[0.1, 0.2], k=[5], budget=[5, 1e9])


def gold_release(doc) -> Released:
    r = Released(doc.text)
    for s, e in merge_spans(doc.gold_spans()):
        r.edits.append(Edit(s, e, "[masked]", "gold"))
    return r


def tune(auditor: Auditor, analyses, docs, grid) -> tuple[Params, list[dict]]:
    index = BM25(register(docs))  # dev-only register: test labels are never touched here
    rows = []
    for tau, tl, k, b in itertools.product(grid["tau"], grid["tau_low"], grid["k"], grid["budget"]):
        P = Params(tau, tl, k, b)
        reps = [auditor.decide(a, P) for a in analyses]
        out = {r.doc_id: Masked(r.masked_spans) for r in reps}
        ranks = attack(index, {r.doc_id: r.released.text for r in reps})
        rows.append({
            **P.as_dict(),
            "quasi_recall": entity_recall(docs, out, False, True),
            "direct_recall": entity_recall(docs, out, True, False),
            "token_precision": token_precision(docs, out),
            "top1": sum(v == 1 for v in ranks.values()) / len(ranks),
            "changed": sum(r.tokens_changed for r in reps) / sum(r.tokens_total for r in reps),
        })
    ok = [r for r in rows if r["token_precision"] >= PRECISION_FLOOR] or rows
    best = min(ok, key=lambda r: (r["top1"], -r["quasi_recall"], -r["token_precision"]))
    return Params(best["tau"], best["tau_low"], best["k"], best["budget"]), rows


def linkage(ranks: dict[str, int], ids: list[str]) -> dict:
    n = len(ids)
    k1 = sum(ranks[i] == 1 for i in ids)
    k5 = sum(ranks[i] <= 5 for i in ids)
    return {
        "top1": k1 / n, "top5": k5 / n,
        "top1_ci": bootstrap(ids, lambda s: sum(ranks[i] == 1 for i in s) / len(s)),
        "top5_ci": bootstrap(ids, lambda s: sum(ranks[i] <= 5 for i in s) / len(s)),
        "top1_wilson": wilson(k1, n), "top5_wilson": wilson(k5, n),
        "median_rank": sorted(ranks[i] for i in ids)[n // 2],
    }


def recall_with_ci(docs, out, direct, quasi) -> dict:
    r, per = entity_recall(docs, out, direct, quasi, per_doc=True)
    ids = [d.doc_id for d in docs]
    return {"value": r, "ci": bootstrap(ids, ratio_stat(per)),
            "hit": sum(h for h, _ in per.values()), "total": sum(t for _, t in per.values())}


def precision_ci(docs, out) -> tuple[float, float]:
    by = {d.doc_id: d for d in docs}
    return bootstrap([d.doc_id for d in docs],
                     lambda s: token_precision([by[i] for i in s], out), n=400)


def system_block(docs, out, released_texts, index, full_index, changed) -> dict:
    ids = [d.doc_id for d in docs]
    ev = evaluate(docs, out)
    return {
        "tab": ev,
        "quasi": recall_with_ci(docs, out, False, True),
        "direct": recall_with_ci(docs, out, True, False),
        "precision_ci": precision_ci(docs, out),
        "linkage_register": linkage(attack(index, released_texts), ids),
        "linkage_fulltext": linkage(attack(full_index, released_texts), ids),
        "tokens_changed": changed,
    }


def misses(docs, out, limit=40) -> dict:
    by_type: dict[str, list[int]] = {}
    examples = []
    for d in docs:
        m = out[d.doc_id]
        for ent in d.entities.values():
            if not ent.is_quasi:
                continue
            ok = entity_masked(d, m, ent)
            by_type.setdefault(ent.entity_type, [0, 0])
            by_type[ent.entity_type][1] += 1
            by_type[ent.entity_type][0] += ok
            if not ok and len(examples) < 400:
                s, e = next((se for se, need in zip(ent.mentions, ent.mention_needs_mask)
                             if need and not entity_masked_mention(d, m, se)), ent.mentions[0])
                examples.append({"doc_id": d.doc_id, "type": ent.entity_type, "text": d.text[s:e],
                                 "context": " ".join(d.text[max(0, s - 70):e + 70].split())})
    # A spread of examples across types for the README and dashboard.
    picked, per = [], {}
    for ex in examples:
        if per.get(ex["type"], 0) < 4 and len(ex["text"]) > 2:
            picked.append(ex)
            per[ex["type"]] = per.get(ex["type"], 0) + 1
    return {"by_type": {k: {"masked": v[0], "total": v[1]} for k, v in sorted(by_type.items())},
            "examples": picked[:limit]}


def entity_masked_mention(doc, masked, se) -> bool:
    from .scorer import mention_masked
    return mention_masked(doc.text, masked, *se)


def case_payload(doc, base: Released, report, rank_base, rank_aud, rank_gold, index) -> dict:
    segs = []
    for text, e in report.released.segments():
        if e is None:
            segs.append([text])
        else:
            segs.append([text, e.source, e.kind, doc.text[e.start:e.end], e.level])
    ents = []
    for dcs in report.decisions:
        en = dcs.entity
        if en.p < 0.05 and dcs.level == 0:
            continue
        ents.append({
            "text": en.canonical, "kind": en.cluster.kind, "p": round(en.p, 3),
            "bits": round(en.bits0, 2), "mentions": len(en.cluster.mentions),
            "level": en.rungs[dcs.level - 1][0] if dcs.level else "kept",
            "replacement": en.rungs[dcs.level - 1][1] if dcs.level else "",
            "bits_after": round(en.bits_at(dcs.level), 2), "reason": dcs.reason,
        })
    ents.sort(key=lambda x: -x["p"] * x["bits"])
    return {
        "doc_id": doc.doc_id, "year": doc.meta.get("year"), "country": doc.meta.get("countries"),
        "chars": len(doc.text),
        "segments": segs,
        "baseline_segments": [[t] if e is None else [t, e.source, e.kind, doc.text[e.start:e.end], e.level]
                              for t, e in base.segments()],
        "entities": ents,
        "exposure_before": round(report.exposure_before, 2),
        "exposure_after": round(report.exposure_after, 2),
        "budget": report.budget,
        "tokens_total": report.tokens_total, "tokens_changed": report.tokens_changed,
        "rank_baseline": rank_base, "rank_auditor": rank_aud, "rank_gold": rank_gold,
        "evidence_baseline": [[t, round(s, 2)] for t, s in evidence(index, base.text, doc.doc_id, 8)],
        "evidence_auditor": [[t, round(s, 2)] for t, s in evidence(index, report.released.text, doc.doc_id, 8)],
    }


def official(span_files: list[str]) -> dict | None:
    py = os.environ.get("TAB_EVAL_PYTHON")
    if not py:
        return None
    cmd = [py, str(ROOT / "tools" / "official_eval.py"), str(ROOT / "data" / "tab" / "echr_test.json"), *span_files]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stderr[-2000:], file=sys.stderr)
        return None
    return json.loads(res.stdout)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="20 test docs, small grid; writes results/quick/")
    args = ap.parse_args(argv)
    t0 = time.time()
    out_dir = RESULTS / "quick" if args.quick else RESULTS
    (out_dir / "spans").mkdir(parents=True, exist_ok=True)

    auditor, dev_analyses, (dev_docs, dev_ner, dev_rel, _), (X, y) = fit_dev()
    params, grid = tune(auditor, dev_analyses, dev_docs, QUICK_GRID if args.quick else GRID)
    auditor.params = params
    print(f"trained on {len(X)} dev entities; chosen {params.as_dict()} ({time.time() - t0:.0f}s)")

    dev_reports = [auditor.decide(a, params) for a in dev_analyses]
    dev_out = {r.doc_id: Masked(r.masked_spans) for r in dev_reports}
    dev_base = {d.doc_id: Masked(dev_rel[d.doc_id].spans) for d in dev_docs}

    test_docs, test_ner, test_rel = prepare("test")
    if args.quick:
        test_docs = test_docs[:20]
    pop = Population([d.text for d in dev_docs] + [d.text for d in prepare_texts("test")])
    analyses = analyse_all(auditor, test_docs, test_ner, test_rel, pop)
    reports = {a.doc_id: auditor.decide(a, params) for a in analyses}

    base_out = {d.doc_id: Masked(test_rel[d.doc_id].spans) for d in test_docs}
    aud_out = {d.doc_id: Masked(reports[d.doc_id].masked_spans) for d in test_docs}
    gold_out = {d.doc_id: Masked(d.gold_spans()) for d in test_docs}

    pool = dev_docs + load_test_pool()
    index = BM25(register(pool))
    full_index = BM25({d.doc_id: terms(d.text) for d in pool})
    total_tokens = sum(r.tokens_total for r in reports.values())
    base_changed = sum(sum(len(terms_raw(d.text[s:e])) for s, e in test_rel[d.doc_id].spans) for d in test_docs)
    aud_changed = sum(r.tokens_changed for r in reports.values())

    base_texts = {d.doc_id: test_rel[d.doc_id].text for d in test_docs}
    aud_texts = {d.doc_id: reports[d.doc_id].released.text for d in test_docs}
    gold_texts = {d.doc_id: gold_release(d).text for d in test_docs}
    systems = {
        "baseline": system_block(test_docs, base_out, base_texts, index, full_index, base_changed / total_tokens),
        "auditor": system_block(test_docs, aud_out, aud_texts, index, full_index,
                                (base_changed + aud_changed) / total_tokens),
        "annotators": system_block(test_docs, gold_out, gold_texts, index, full_index,
                                   sum(len(terms_raw(d.text[s:e])) for d in test_docs
                                       for s, e in merge_spans(d.gold_spans())) / total_tokens),
    }
    orig_ranks = attack(index, {d.doc_id: d.text for d in test_docs})
    r_base = attack(index, base_texts)
    r_aud = attack(index, aud_texts)
    r_gold = attack(index, gold_texts)
    ids = [d.doc_id for d in test_docs]
    paired = bootstrap(ids, lambda s: (sum(r_base[i] == 1 for i in s) - sum(r_aud[i] == 1 for i in s)) / len(s))
    quasi_gain = bootstrap(ids, lambda s: _quasi(test_docs, aud_out, s) - _quasi(test_docs, base_out, s), n=600)

    # Span files in TAB's format, and the official scorer if available.
    for name, out in (("baseline", base_out), ("auditor", aud_out)):
        (out_dir / "spans" / f"{name}_test.json").write_text(
            json.dumps({k: [list(x) for x in v.spans] for k, v in out.items()}))
    off = None if args.quick else official([str(out_dir / "spans" / f"{n}_test.json") for n in ("baseline", "auditor")])
    if off:
        (out_dir / "official_test.json").write_text(json.dumps({
            "official": off,
            "port": {n: systems[n]["tab"] for n in ("baseline", "auditor")},
        }, indent=1))

    still = [i for i in ids if r_aud[i] == 1]
    result = {
        "generated_s": round(time.time() - t0, 1),
        "n_test_docs": len(test_docs), "n_annotations": sum(len(d.annotators) for d in test_docs),
        "pool": len(pool),
        "params": params.as_dict(), "precision_floor": PRECISION_FLOOR,
        "grid": grid,
        "dev": {
            "baseline": {k: v for k, v in evaluate(dev_docs, dev_base).items() if not isinstance(v, dict)},
            "auditor": {k: v for k, v in evaluate(dev_docs, dev_out).items() if not isinstance(v, dict)},
        },
        "test": systems,
        "original_top1": sum(v == 1 for v in orig_ranks.values()) / len(orig_ranks),
        "paired_top1_drop_ci": paired,
        "quasi_gain_ci": quasi_gain,
        "misses": misses(test_docs, aud_out),
        "still_linked": [{"doc_id": i, "evidence": [t for t, _ in evidence(index, aud_texts[i], i, 6)]}
                         for i in still[:15]],
        "audit_actions": _action_counts(reports.values()),
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=1, default=float))
    (out_dir / "model.json").write_text(json.dumps({
        "weights": json.loads(auditor.model.to_json()),
        "lexicon": {k: sorted(v) for k, v in auditor.lexicon.items()},
        "params": params.as_dict(),
    }, indent=1))
    by = {d.doc_id: d for d in test_docs}
    cases = [case_payload(by[i], test_rel[i], reports[i], r_base[i], r_aud[i], r_gold[i], index) for i in ids]
    (out_dir / "cases.json").write_text(json.dumps(cases, ensure_ascii=False))
    _print_summary(result)
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")


def _quasi(docs, out, sample):
    by = {d.doc_id: d for d in docs}
    from collections import Counter
    c = Counter(sample)
    h = t = 0
    for i, n in c.items():
        r, per = entity_recall([by[i]], out, False, True, per_doc=True)
        hh, tt = per[i]
        h += hh * n
        t += tt * n
    return h / t if t else 0.0


def _action_counts(reports) -> dict:
    from collections import Counter
    c = Counter()
    for r in reports:
        for e in r.released.edits:
            if e.source == "auditor":
                c[f"{e.kind}:{e.level}"] += 1
    return dict(c.most_common())


def terms_raw(s: str):
    from .text import WORD
    return WORD.findall(s)


_TEST_CACHE = {}


def load_test_pool():
    from .tab import load_split
    if "test" not in _TEST_CACHE:
        _TEST_CACHE["test"] = load_split("test")
    return _TEST_CACHE["test"]


def prepare_texts(split):
    return load_test_pool() if split == "test" else []


def _print_summary(r) -> None:
    for name in ("baseline", "auditor", "annotators"):
        s = r["test"][name]
        print(f"{name:11s} quasi {s['quasi']['value']:.3f} {tuple(round(x, 3) for x in s['quasi']['ci'])} "
              f"direct {s['direct']['value']:.3f} prec {s['tab']['token_precision']:.3f} "
              f"top1 {s['linkage_register']['top1']:.3f} top5 {s['linkage_register']['top5']:.3f} "
              f"fulltext-top1 {s['linkage_fulltext']['top1']:.3f} changed {s['tokens_changed']:.3f}")


if __name__ == "__main__":
    main()
