"""pypostal-style `parse_address`, backed by repostal.

    from repostal.postal.parser import parse_address
    parse_address("221B Baker Street, London NW1 6XE, UK")

Same as pypostal: the call, the return shape (a list of `(value, label)` pairs in input
order) and the label set. Different: libpostal lower-cases and normalises its values, this
does not, so values are the input's own text. `language` and `country` are accepted and
ignored. Importing this module loads no model; the default model loads on the first call.
"""
from __future__ import annotations

from .. import parse


def parse_address(
    address: str, language: str | None = None, country: str | None = None
) -> list[tuple[str, str]]:
    """Parse one address into `(value, label)` pairs, in the order the parts appear.

    Every component is kept, including repeated labels. `language` and `country` are
    hints in libpostal and are ignored here. Values are not lower-cased or normalised.
    """
    return [(c.value, c.label) for c in parse(address).components]
