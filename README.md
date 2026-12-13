# Residual-risk auditor for stand-in data

Runs after stand-in substitution and measures, then reduces, what can still identify a person: places, organisations, jobs, amounts and events. Unofficial demo for [Hardshell](https://hardshell.ai), built only from public information. Not affiliated with or endorsed by Hardshell.

**The problem.** Hardshell replaces names, IDs and dates before text reaches the model provider ([how it works](https://hardshell.ai/how-it-works)). Its own guide says "a model can often identify a person from contextual details even after names are replaced" ([guide](https://hardshell.ai/pii-redaction-masking-tokenization-substitution-llm)). Under the EDPB's 2025 pseudonymisation guidelines, data that can be linked back to someone stays personal data. Today there is no number a buyer can point to.

**Run it.** Open `site/index.html` (offline, no keys). Rebuild everything with `./check.sh`.

## Results (127 held-out ECHR judgments, Text Anonymization Benchmark)

| | Substitution only | With auditor | TAB annotators |
|---|---|---|---|
| Re-identified by linkage attack, top 1 | 87% (81-93) | **67%** (59-76) | 54% |
| Re-identified, top 5 | 98% (94-100) | **84%** (76-90) | 78% |
| Quasi-identifier entity recall | 0.729 | **0.907** (0.89-0.92) | 1.0 |
| Direct-identifier entity recall | 0.984 | **0.999** | 1.0 |
| Uniform token precision | 0.889 | **0.758** | 0.735 |
| Words changed | 10% | 15% | 16% |

Recall and precision are from TAB's own `evaluation.py` (the stdlib port in `scorer.py` agrees within 0.001; `tests/test_tab_data.py` checks it). Brackets: bootstrap 95% over documents. Paired, the auditor cuts top-1 re-identification by 13-28 points. Published TAB test baselines for context (paper Tables 7 and 9): neural NER 0.874 quasi recall at 0.441 precision, Presidio 0.758 at 0.761, a Longformer fine-tuned on the 1,014-document train split 0.916 at 0.836. This auditor learns from the 127 dev documents only and stays behind that Longformer on precision.

**Misses.** Events and personal circumstances (MISC 43% of tokens covered) and demographics/jobs (55%). A stronger adversary holding the full original judgments still matches 98% of cases from the narrative, with or without anyone's masking. Examples are in `results/results.json` and on the dashboard.

## How it works (`qi_audit/`, Python 3 stdlib only)

1. `baseline.py`: the substitution being audited. Regex plus cached spaCy entities replace names, codes and dates with consistent stand-ins; dates shift by a fixed 400 days.
2. `candidates.py`: spans left over. Entity spans the substitution layer already computed for labels it does not replace, plus stdlib detectors for capitalised place and organisation names, money, measures, ages, occupations, kinship and rare words.
3. `coref.py`: groups mentions into entities (canonical value, declared aliases, subset names with the same head word, surnames) and finds every other occurrence, because TAB counts an entity only if all its mentions are covered.
4. `model.py`: logistic regression (SGD, soft labels = share of annotators who masked) giving each entity a risk score. `population.py`: rarity in bits, from how many of the 254 cases share the value.
5. `generalize.py` + `auditor.py`: each risky entity moves to the first rung of its ladder that at least k cases share (12 May > May; Sinop > a place in Turkey; Sinop Assize Court > Assize Court; SEK 775,000 > SEK 500,000-1,000,000; aged 45 > aged 40-49). Then, while rare values remain in the document, the change with the best exposure drop per word changed is applied.
6. `attack.py`: BM25 adversary over a register of every annotated value of the 254 dev and test cases. `stats.py`: bootstrap and Wilson intervals.

Tuning used dev only: 216 settings, out-of-fold risk scores, chosen as the lowest dev re-identification with precision at least 0.75 (how far TAB's annotators agree with each other on dev). Test was run once with that setting.

```
python3 -m unittest discover -s tests                 # 22 tests
python3 -m qi_audit.evaluate                          # full run (~2 min), writes results/
python3 -m qi_audit.build                             # site/index.html from results/
python3 -m qi_audit report 001-61807                  # per-document risk report (HTML)
python3 -m qi_audit audit examples/hr_note.txt -o r.html --print-text   # any text
```
The official scorer needs spaCy, so it runs in a separate venv: set `TAB_EVAL_PYTHON` to its Python before `evaluate`; `tools/spacy_ner.py` wrote the cached entities in `data/ner/`.

## How it would plug into Hardshell

Same provider boundary, straight after substitution, reusing the entity spans that step already found. Per request it returns the generalised text and a report (risk, rarity, action and reason for every entity). Across a pilot corpus it gives the re-identification numbers a security reviewer or DPO can put in a pseudonymisation assessment. The risk model would be retrained on a few hundred labelled customer documents.

## Limits

ECHR judgments are not enterprise documents. BM25 over known values is weaker than an LLM reasoning over clues ([Staab et al. 2023](https://arxiv.org/abs/2310.07298)). Spans come from heuristics and spaCy, not Hardshell's detector. Dev and test share a domain, which flatters the corpus-learned place gazetteer. Most changes (2,095 of 2,743 on test) are still outright removal; finer ladders would need a real gazetteer and occupation taxonomy.

## Data and licences

Text Anonymization Benchmark, Pilán et al. 2022, [arXiv:2202.00443](https://arxiv.org/abs/2202.00443), Norsk Regnesentral, MIT (`data/tab/LICENSE.txt`); only the dev and test splits and `evaluation.py` are included. The judgments are public documents of the European Court of Human Rights. IBM Plex fonts: SIL OFL. Code: MIT.
