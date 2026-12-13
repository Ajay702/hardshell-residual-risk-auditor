"""Command line.

  python3 -m qi_audit report 001-61807            # risk report for a TAB test case (offline, from results/)
  python3 -m qi_audit audit letter.txt -o r.html  # audit any text with the trained auditor

`audit` runs without spaCy: substitution falls back to regex (titled names, codes,
dates) and the auditor uses its own detectors. Pass already-substituted text with
--substituted to skip the substitution step.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .auditor import Auditor, Params
from .baseline import substitute
from .model import Logistic
from .population import Population
from .release import Released
from .report import render
from .tab import ROOT, load_split


def load_auditor() -> Auditor:
    m = json.loads((ROOT / "results" / "model.json").read_text())
    return Auditor(Logistic(m["weights"]), {k: set(v) for k, v in m["lexicon"].items()}, Params(**m["params"]))


def cmd_report(args) -> None:
    cases = {c["doc_id"]: c for c in json.loads((ROOT / "results" / "cases.json").read_text())}
    if args.doc_id not in cases:
        sys.exit(f"unknown test document {args.doc_id}; try one of {', '.join(list(cases)[:5])} ...")
    res = json.loads((ROOT / "results" / "results.json").read_text())
    out = Path(args.out or ROOT / "reports" / f"{args.doc_id}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(cases[args.doc_id], res["pool"]))
    print(out)


def cmd_audit(args) -> None:
    text = Path(args.file).read_text(encoding="utf-8")
    auditor = load_auditor()
    texts = [d.text for d in load_split("dev")] + [d.text for d in load_split("test")] + [text]
    pop = Population(texts)
    released = Released(text) if args.substituted else substitute(text, [])
    a = auditor.analyse("input", text, released, [], pop)
    rep = auditor.decide(a)
    segs = [[t] if e is None else [t, e.source, e.kind, text[e.start:e.end], e.level]
            for t, e in rep.released.segments()]
    ents = [{"text": d.entity.canonical, "kind": d.entity.cluster.kind, "p": round(d.entity.p, 3),
             "bits": round(d.entity.bits0, 2), "mentions": len(d.entity.cluster.mentions),
             "level": d.entity.rungs[d.level - 1][0] if d.level else "kept",
             "replacement": d.entity.rungs[d.level - 1][1] if d.level else "", "reason": d.reason}
            for d in rep.decisions if d.entity.p >= 0.05 or d.level]
    ents.sort(key=lambda x: -x["p"] * x["bits"])
    case = {"doc_id": Path(args.file).name, "segments": segs, "entities": ents,
            "exposure_before": rep.exposure_before, "exposure_after": rep.exposure_after,
            "budget": rep.budget, "tokens_total": rep.tokens_total, "tokens_changed": rep.tokens_changed}
    if args.out:
        Path(args.out).write_text(render(case, pop.n))
        print(f"report: {args.out}", file=sys.stderr)
    print(json.dumps({"exposure_before": round(rep.exposure_before, 2), "exposure_after": round(rep.exposure_after, 2),
                      "generalised": [e for e in ents if e["level"] != "kept"]}, indent=1, ensure_ascii=False))
    if args.print_text:
        print(rep.released.text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="qi_audit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="HTML risk report for a TAB test case")
    r.add_argument("doc_id")
    r.add_argument("-o", "--out")
    r.set_defaults(fn=cmd_report)
    a = sub.add_parser("audit", help="audit a text file")
    a.add_argument("file")
    a.add_argument("-o", "--out", help="write an HTML report here")
    a.add_argument("--substituted", action="store_true", help="input is already substituted")
    a.add_argument("--print-text", action="store_true", help="print the released text")
    a.set_defaults(fn=cmd_audit)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
