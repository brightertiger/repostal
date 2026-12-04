"""repostal: address text in, labelled address parts out.

    >>> import repostal
    >>> repostal.Parser().parse("221B Baker Street, London").to_dict()
"""
from __future__ import annotations

from functools import lru_cache

from .parser import Parser
from .results import Component, Parsed

__all__ = ["Component", "Parsed", "Parser", "parse"]
__version__ = "0.1.0"


@lru_cache(maxsize=None)
def _default() -> Parser:
    return Parser()


def parse(text: str) -> Parsed:
    """Parse one address with the default model, loaded on first use."""
    return _default().parse(text)
