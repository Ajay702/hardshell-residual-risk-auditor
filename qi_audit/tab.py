"""Loader for the Text Anonymization Benchmark (TAB) JSON files.

Each document has one or more annotators. Each annotator marks entity mentions with
an entity_id (coreference within that annotator), an entity_type and an
identifier_type (DIRECT, QUASI or NO_MASK).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


@dataclass
class Entity:
    entity_id: str
    annotator: str
    entity_type: str
    mentions: list[tuple[int, int]] = field(default_factory=list)
    mention_needs_mask: list[bool] = field(default_factory=list)
    is_direct: bool = False

    @property
    def needs_mask(self) -> bool:
        # TAB's rule: an entity with any maskable mention must be masked.
        return any(self.mention_needs_mask)

    @property
    def is_quasi(self) -> bool:
        return self.needs_mask and not self.is_direct


@dataclass
class Doc:
    doc_id: str
    text: str
    split: str
    meta: dict
    entities: dict[str, Entity]

    @property
    def annotators(self) -> list[str]:
        return sorted({e.annotator for e in self.entities.values()})

    def entities_of(self, annotator: str) -> list[Entity]:
        return [e for e in self.entities.values() if e.annotator == annotator]

    def gold_spans(self, kinds=("DIRECT", "QUASI")) -> list[tuple[int, int]]:
        """Union over annotators of mentions to mask (used for the 'gold' reference)."""
        spans = set()
        for e in self.entities.values():
            for (s, t), need in zip(e.mentions, e.mention_needs_mask):
                if need and (("DIRECT" in kinds and e.is_direct) or ("QUASI" in kinds and not e.is_direct)):
                    spans.add((s, t))
        return sorted(spans)


def _build(raw: dict) -> Doc:
    entities: dict[str, Entity] = {}
    for annotator, ann in raw["annotations"].items():
        for m in ann["entity_mentions"]:
            eid = m["entity_id"]
            need = m["identifier_type"] in ("DIRECT", "QUASI")
            ent = entities.get(eid)
            if ent is None:
                ent = entities[eid] = Entity(eid, annotator, m["entity_type"],
                                             is_direct=m["identifier_type"] == "DIRECT")
            ent.mentions.append((m["start_offset"], m["end_offset"]))
            ent.mention_needs_mask.append(need)
    return Doc(raw["doc_id"], raw["text"], raw["dataset_type"], raw.get("meta", {}), entities)


def load_split(split: str, path: Path | None = None) -> list[Doc]:
    path = path or DATA / "tab" / f"echr_{split}.json"
    return [_build(r) for r in json.loads(Path(path).read_text(encoding="utf-8"))]


def load_spacy_cache(split: str) -> dict[str, list[tuple[int, int, str]]]:
    """Cached spaCy entities (written by tools/spacy_ner.py). Empty dict if missing."""
    p = DATA / "ner" / f"spacy_{split}.json"
    if not p.exists():
        return {}
    return {k: [tuple(x) for x in v] for k, v in json.loads(p.read_text()).items()}
