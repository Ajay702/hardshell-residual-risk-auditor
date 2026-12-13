"""Build the static dashboard site/index.html from results/ (no model calls, no network).

    python3 -m qi_audit.build
"""
from __future__ import annotations

import html
import json
import re

from .report import render
from .tab import ROOT

SITE = ROOT / "site"
FEATURED = "001-61807"


def esc(s: str) -> str:
    return html.escape(s, quote=False)


def from_facts(segments) -> list:
    """Drop everything before THE FACTS, so the panels open on the story."""
    for i, seg in enumerate(segments):
        if len(seg) == 1 and "THE FACTS" in seg[0]:
            return [[seg[0][seg[0].index("THE FACTS"):]]] + segments[i + 1:]
    return segments


def render_view(segments, mode: str) -> str:
    out = []
    for seg in segments:
        if len(seg) == 1:
            out.append(esc(seg[0]))
            continue
        text, source, kind, original, level = seg
        if source == "baseline":
            out.append(f'<span class="sub">{esc(text)}</span>')
        elif mode == "before":
            out.append(f'<span class="clue">{esc(original)}</span>')
        else:
            out.append(f'<span class="gen"><s>{esc(original)}</s> {esc(text)}</span>')
    return "".join(out).strip()


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def ci(c) -> str:
    return f"{100 * c[0]:.0f}–{100 * c[1]:.0f}%"


def case_entry(c: dict, pool: int) -> dict:
    segs = from_facts(c["segments"])
    changed = [e for e in c["entities"] if e["level"] != "kept"]
    kept = [e for e in c["entities"] if e["level"] == "kept" and e["p"] >= 0.15]
    rows = []
    for e in (changed[:7] + kept[:2]):
        shared = max(1, round((pool + 1) * 2 ** (-e["bits"]) - 1))
        rows.append([e["text"], e["kind"].lower(), round(e["p"], 2), shared, e["level"], e["replacement"]])
    return {
        "id": c["doc_id"], "year": c.get("year"),
        "before": render_view(segs, "before"), "after": render_view(segs, "after"),
        "rb": c["rank_baseline"], "ra": c["rank_auditor"], "rg": c["rank_gold"],
        "eb": [t for t, _ in c["evidence_baseline"][:6]], "ea": [t for t, _ in c["evidence_auditor"][:6]],
        "xb": c["exposure_before"], "xa": c["exposure_after"],
        "tc": c["tokens_changed"], "tt": c["tokens_total"],
        "rows": rows, "n_changed": len(changed),
    }


def scatter(grid, chosen, floor) -> str:
    """Dev-split trade-off: token precision (x) against re-identification (y)."""
    W, H, L, B, T, R = 420, 260, 46, 36, 12, 12
    xs = [g["token_precision"] for g in grid]
    x0, x1 = 0.6, 0.85
    y0, y1 = 0.6, 1.0

    def px(x):
        return L + (x - x0) / (x1 - x0) * (W - L - R)

    def py(y):
        return T + (1 - (y - y0) / (y1 - y0)) * (H - T - B)

    parts = [f'<svg viewBox="0 0 {W} {H}" class="w-full" role="img" aria-label="Trade-off on the dev split">']
    for t in (0.6, 0.65, 0.7, 0.75, 0.8, 0.85):
        parts.append(f'<line x1="{px(t):.1f}" x2="{px(t):.1f}" y1="{T}" y2="{H - B}" stroke="#efede8"/>')
        parts.append(f'<text x="{px(t):.1f}" y="{H - B + 16}" font-size="11" text-anchor="middle" fill="#6b6a65">{t:.2f}</text>')
    for t in (0.6, 0.7, 0.8, 0.9, 1.0):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py(t):.1f}" y2="{py(t):.1f}" stroke="#efede8"/>')
        parts.append(f'<text x="{L - 6}" y="{py(t) + 4:.1f}" font-size="11" text-anchor="end" fill="#6b6a65">{100 * t:.0f}%</text>')
    parts.append(f'<line x1="{px(floor):.1f}" x2="{px(floor):.1f}" y1="{T}" y2="{H - B}" stroke="#1c1c1a" stroke-dasharray="3 3"/>')
    parts.append(f'<text x="{px(floor) + 5:.1f}" y="{T + 11}" font-size="11" fill="#1c1c1a">precision floor</text>')
    for g in grid:
        if not (x0 <= g["token_precision"] <= x1 and y0 <= g["top1"] <= y1):
            continue
        parts.append(f'<circle cx="{px(g["token_precision"]):.1f}" cy="{py(g["top1"]):.1f}" r="2.6" fill="#b9b5ab"/>')
    parts.append(f'<circle cx="{px(chosen["token_precision"]):.1f}" cy="{py(chosen["top1"]):.1f}" r="5" fill="#0f6b5c"/>')
    parts.append(f'<text x="{W / 2 + L / 2:.0f}" y="{H - 4}" font-size="11" text-anchor="middle" fill="#6b6a65">token precision (higher = less over-masking)</text>')
    parts.append("</svg>")
    del xs
    return "".join(parts)


def main() -> None:
    res = json.loads((ROOT / "results" / "results.json").read_text())
    cases = json.loads((ROOT / "results" / "cases.json").read_text())
    official = {}
    p = ROOT / "results" / "official_test.json"
    if p.exists():
        official = json.loads(p.read_text())["official"]
    pool = res["pool"]
    entries = [case_entry(c, pool) for c in cases]
    entries.sort(key=lambda e: (e["id"] != FEATURED, -(e["ra"] - e["rb"])))

    T = res["test"]
    b, a, g = T["baseline"], T["auditor"], T["annotators"]

    def off(name, key, fallback):
        o = official.get(f"{name}_test")
        return o[key] if o else fallback

    q_b = off("baseline", "recall_quasi_entities", b["quasi"]["value"])
    q_a = off("auditor", "recall_quasi_entities", a["quasi"]["value"])
    d_b = off("baseline", "recall_direct_entities", b["direct"]["value"])
    d_a = off("auditor", "recall_direct_entities", a["direct"]["value"])
    p_b = off("baseline", "token_precision", b["tab"]["token_precision"])
    p_a = off("auditor", "token_precision", a["tab"]["token_precision"])
    L = {k: v["linkage_register"] for k, v in T.items()}
    F = {k: v["linkage_fulltext"] for k, v in T.items()}
    chosen = next(x for x in res["grid"] if all(x[k] == res["params"][k] for k in res["params"]))
    drop = res["paired_top1_drop_ci"]
    gain = res["quasi_gain_ci"]

    # Per-type QUASI recall (entity level) after the auditor, and the baseline from the TAB port.
    by_type = res["misses"]["by_type"]
    type_names = {"PERSON": "people", "DATETIME": "dates", "CODE": "codes", "ORG": "organisations",
                  "LOC": "places", "DEM": "demographics, jobs", "QUANTITY": "amounts, ages", "MISC": "events, other"}
    base_tok = b["tab"]["token_recall_by_type"]
    aud_tok = a["tab"]["token_recall_by_type"]
    type_rows = "".join(
        f'<tr><td class="py-1.5 pr-3">{type_names[t]}</td>'
        f'<td class="py-1.5 pr-3 w-56"><div class="bar"><span class="b0" style="width:{100 * base_tok.get(t, 0):.0f}%"></span>'
        f'<span class="b1" style="width:{100 * aud_tok.get(t, 0):.0f}%"></span></div></td>'
        f'<td class="py-1.5 mono text-right">{pct(base_tok.get(t, 0))} → {pct(aud_tok.get(t, 0))}</td></tr>'
        for t in ("ORG", "LOC", "DEM", "QUANTITY", "MISC", "PERSON", "DATETIME", "CODE") if t in by_type)
    miss_ex = []
    seen = set()
    for ex in res["misses"]["examples"]:
        if ex["type"] in ("MISC", "DEM", "QUANTITY", "ORG") and ex["type"] not in seen and len(ex["text"]) < 40:
            seen.add(ex["type"])
            ctx = ex["context"]
            i = ctx.find(ex["text"])
            ctx_html = esc(ctx[:i]) + f'<span class="clue">{esc(ex["text"])}</span>' + esc(ctx[i + len(ex["text"]):]) if i >= 0 else esc(ctx)
            miss_ex.append(f'<li class="py-2 border-t border-line first:border-0"><span class="text-muted">{type_names[ex["type"]]}:</span> …{ctx_html}…</li>')

    actions = res["audit_actions"]
    n_region = actions.get("PLACE:region", 0)
    n_type = actions.get("ORG:type", 0)
    n_band = sum(v for k, v in actions.items() if k.endswith(":band"))
    n_cat = sum(v for k, v in actions.items() if k.endswith(":category"))
    n_sup = sum(v for k, v in actions.items() if k.endswith(":suppressed"))
    n_all = sum(actions.values())

    data = json.dumps(entries, ensure_ascii=False).replace("</", "<\\/")
    tpl = (ROOT / "qi_audit" / "template.html").read_text()
    out = (tpl
           .replace("{{DATA}}", data)
           .replace("{{POOL}}", str(pool))
           .replace("{{N_TEST}}", str(res["n_test_docs"]))
           .replace("{{TOP1_B}}", pct(L["baseline"]["top1"])).replace("{{TOP1_A}}", pct(L["auditor"]["top1"]))
           .replace("{{TOP1_G}}", pct(L["annotators"]["top1"]))
           .replace("{{TOP1_B_CI}}", ci(L["baseline"]["top1_ci"])).replace("{{TOP1_A_CI}}", ci(L["auditor"]["top1_ci"]))
           .replace("{{TOP1_G_CI}}", ci(L["annotators"]["top1_ci"]))
           .replace("{{TOP5_B}}", pct(L["baseline"]["top5"])).replace("{{TOP5_A}}", pct(L["auditor"]["top5"]))
           .replace("{{TOP5_G}}", pct(L["annotators"]["top5"]))
           .replace("{{TOP5_B_CI}}", ci(L["baseline"]["top5_ci"])).replace("{{TOP5_A_CI}}", ci(L["auditor"]["top5_ci"]))
           .replace("{{TOP5_G_CI}}", ci(L["annotators"]["top5_ci"]))
           .replace("{{FT_B}}", pct(F["baseline"]["top1"])).replace("{{FT_A}}", pct(F["auditor"]["top1"]))
           .replace("{{FT_G}}", pct(F["annotators"]["top1"]))
           .replace("{{Q_B}}", pct(q_b)).replace("{{Q_A}}", pct(q_a))
           .replace("{{Q_B_CI}}", ci(b["quasi"]["ci"])).replace("{{Q_A_CI}}", ci(a["quasi"]["ci"]))
           .replace("{{D_B}}", pct(d_b)).replace("{{D_A}}", pct(d_a))
           .replace("{{P_B}}", f"{p_b:.2f}").replace("{{P_A}}", f"{p_a:.2f}")
           .replace("{{P_G}}", f"{g['tab']['token_precision']:.2f}")
           .replace("{{P_B_CI}}", f"{b['precision_ci'][0]:.2f}–{b['precision_ci'][1]:.2f}")
           .replace("{{P_A_CI}}", f"{a['precision_ci'][0]:.2f}–{a['precision_ci'][1]:.2f}")
           .replace("{{CH_B}}", pct(b["tokens_changed"])).replace("{{CH_A}}", pct(a["tokens_changed"]))
           .replace("{{CH_G}}", pct(g["tokens_changed"]))
           .replace("{{DROP_CI}}", f"{100 * drop[0]:.0f}–{100 * drop[1]:.0f}")
           .replace("{{GAIN_CI}}", f"{100 * gain[0]:.0f}–{100 * gain[1]:.0f}")
           .replace("{{SCATTER}}", scatter(res["grid"], chosen, res["precision_floor"]))
           .replace("{{N_GRID}}", str(len(res["grid"])))
           .replace("{{DEV_TOP1}}", pct(chosen["top1"])).replace("{{DEV_P}}", f"{chosen['token_precision']:.2f}")
           .replace("{{FLOOR}}", f"{res['precision_floor']:.2f}")
           .replace("{{TAU}}", f"{res['params']['tau']:g}").replace("{{TAU_LOW}}", f"{res['params']['tau_low']:g}")
           .replace("{{K}}", str(res["params"]["k"]))
           .replace("{{TYPE_ROWS}}", type_rows)
           .replace("{{MISSES}}", "".join(miss_ex[:4]))
           .replace("{{N_ALL}}", f"{n_all:,}").replace("{{N_REGION}}", str(n_region)).replace("{{N_TYPE}}", str(n_type))
           .replace("{{N_BAND}}", str(n_band)).replace("{{N_CAT}}", str(n_cat)).replace("{{N_SUP}}", f"{n_sup:,}")
           .replace("{{N_ANN}}", str(res["n_annotations"])))
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(out)
    featured = next(c for c in cases if c["doc_id"] == FEATURED)
    (SITE / f"report-{FEATURED}.html").write_text(render(featured, pool))
    print(SITE / "index.html", f"{len(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
