"""Result types. Frozen dataclasses, so fields can be added without breaking callers."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Component:
    """One labelled part of an address; `value` is exactly `text[start:end]` of the input.
    `score` is the lowest label probability among the component's words."""

    label: str
    value: str
    start: int
    end: int
    score: float


@dataclass(frozen=True)
class Parsed:
    """A parsed address: the input text, its components in text order, and whether the
    text was longer than the model reads (words past that point get no label)."""

    text: str
    components: tuple[Component, ...]
    truncated: bool = False

    def to_dict(self) -> dict[str, str]:
        """Label to value, keeping the first component of each label."""
        out: dict[str, str] = {}
        for c in self.components:
            out.setdefault(c.label, c.value)
        return out

    def get(self, label: str) -> str | None:
        """Value of the first component with this label, or None."""
        return self.to_dict().get(label)
