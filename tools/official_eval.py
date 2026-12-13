"""Score masked-span files with TAB's official evaluation.py (needs the spaCy venv).

Usage: python tools/official_eval.py data/tab/echr_test.json results/spans/a.json [b.json ...]
Writes the measures as JSON to stdout. Works around the upstream CLI, whose
masked_output_file argument is declared nargs="+" but opened as a single path.
"""
import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("tab_eval", ROOT / "data" / "tab" / "evaluation.py")
tab_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tab_eval)

gold_file, *outputs = sys.argv[1:]
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    gold = tab_eval.GoldCorpus(gold_file)
result = {}
for path in outputs:
    masked = tab_eval.get_masked_docs_from_file(path)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result[Path(path).stem] = tab_eval.evaluate(gold, masked)
print(json.dumps(result, indent=1))
