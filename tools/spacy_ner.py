"""Cache spaCy en_core_web_md entities for the TAB dev and test texts.

Run once, in a separate venv that has spaCy (see README). The engine itself is
stdlib-only and only reads the cached JSON this writes to data/ner/.
"""
import json
import sys
from pathlib import Path

import spacy

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    nlp = spacy.load("en_core_web_md")
    out_dir = ROOT / "data" / "ner"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in sys.argv[1:] or ["dev", "test"]:
        docs = json.loads((ROOT / "data" / "tab" / f"echr_{split}.json").read_text())
        cache = {}
        for d in docs:
            parsed = nlp(d["text"])
            cache[d["doc_id"]] = [[e.start_char, e.end_char, e.label_] for e in parsed.ents]
        (out_dir / f"spacy_{split}.json").write_text(json.dumps(cache))
        print(split, len(cache), "docs")


if __name__ == "__main__":
    main()
