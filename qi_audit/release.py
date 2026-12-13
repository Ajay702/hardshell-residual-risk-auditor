"""Apply span replacements to a text and keep an offset map back to the original."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Edit:
    start: int
    end: int
    replacement: str
    source: str            # "baseline" or "auditor"
    kind: str = ""         # PERSON, DATE, CODE, PLACE, ORG, ...
    level: str = ""        # name of the generalisation level applied
    cluster: str = ""      # entity cluster id (auditor edits)


@dataclass
class Released:
    original: str
    edits: list[Edit] = field(default_factory=list)

    @property
    def text(self) -> str:
        out, pos = [], 0
        for e in sorted(self.edits, key=lambda x: x.start):
            out.append(self.original[pos:e.start])
            out.append(e.replacement)
            pos = e.end
        out.append(self.original[pos:])
        return "".join(out)

    @property
    def spans(self) -> list[tuple[int, int]]:
        return sorted((e.start, e.end) for e in self.edits)

    def covered(self) -> set[int]:
        return {i for e in self.edits for i in range(e.start, e.end)}

    def is_free(self, s: int, t: int) -> bool:
        return all(t <= e.start or s >= e.end for e in self.edits)

    def add(self, edit: Edit) -> bool:
        if not self.is_free(edit.start, edit.end):
            return False
        self.edits.append(edit)
        return True

    def segments(self):
        """(text, edit-or-None) pieces of the released text, for rendering."""
        pos = 0
        for e in sorted(self.edits, key=lambda x: x.start):
            if e.start > pos:
                yield self.original[pos:e.start], None
            yield e.replacement, e
            pos = e.end
        if pos < len(self.original):
            yield self.original[pos:], None
