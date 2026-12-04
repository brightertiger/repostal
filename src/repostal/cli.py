"""Command line.

    repostal parse "221B Baker Street, London"   # or one address per line on stdin
    repostal download [model]                    # fetch a bundle, print its directory

`parse` prints one JSON object per address: text, components, truncated.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from itertools import islice

from .bundle import resolve
from .parser import Parser


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="repostal", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("parse", help="parse addresses to JSON lines")
    p.add_argument("text", nargs="*", help="addresses (default: lines on stdin)")
    p.add_argument("--model", help="bundle directory, model name or Hub repo id")
    p.add_argument("--threads", type=int, help="default: all available cores")
    d = sub.add_parser("download", help="download a model bundle and print its directory")
    d.add_argument("model", nargs="?")
    for q in (p, d):
        q.add_argument("--revision")
        q.add_argument("--cache-dir")
    a = ap.parse_args(argv)
    try:
        if a.command == "download":
            print(resolve(a.model, revision=a.revision, cache_dir=a.cache_dir))
            return
        parser = Parser(a.model, revision=a.revision, threads=a.threads, cache_dir=a.cache_dir)
    except (OSError, ValueError) as e:  # no bundle: a message, not a traceback
        ap.exit(1, f"repostal: {e}\n")
    lines = iter(a.text) if a.text else (line.rstrip("\r\n") for line in sys.stdin)
    while chunk := list(islice(lines, 1024)):
        for r in parser.parse_batch(chunk):
            print(json.dumps(dataclasses.asdict(r), ensure_ascii=False))


if __name__ == "__main__":
    main()
