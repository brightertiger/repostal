"""Command line.

    repostal parse "221B Baker Street, London"   # or one address per line on stdin
    repostal download [model]                    # fetch a bundle, print its directory

`parse` prints one JSON object per address: text, components, truncated. Text is UTF-8 in and
out, and each line's result is printed without waiting for more input.
"""
from __future__ import annotations

import argparse
import codecs
import dataclasses
import errno
import io
import json
import os
import sys
from collections.abc import Iterator

from .bundle import resolve
from .parser import Parser

BATCH = 1024  # most addresses per parse_batch call


def _stdin_lines() -> Iterator[list[str]]:
    """Lists of the complete lines on stdin, decoded as UTF-8, each as soon as it can be
    read: a slow writer gives short lists, a file or fast pipe long ones. Split on "\\n"
    only, without their line ending, as in js/src/cli.js."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    rest = ""
    while data := sys.stdin.buffer.read1(1 << 16):
        *lines, rest = (rest + decoder.decode(data)).split("\n")
        yield [line.rstrip("\r") for line in lines]
    rest += decoder.decode(b"", final=True)
    if rest:
        yield [rest.rstrip("\r")]


def _positive_int(s: str) -> int:
    if not (s.isascii() and s.isdigit() and int(s) > 0):
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {s!r}")
    return int(s)


def main(argv: list[str] | None = None) -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        # backslashreplace: a lone surrogate is printed as its JSON escape
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    try:
        _run(argv)
        sys.stdout.flush()
    except OSError as e:
        # a closed pipe: the reader, e.g. `head`, has all it wants. Windows may say EINVAL
        windows_closed = sys.platform == "win32" and e.errno == errno.EINVAL
        if not (isinstance(e, BrokenPipeError) or windows_closed):
            raise
        # so that the flush at interpreter exit does not fail again
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def _run(argv: list[str] | None) -> None:
    ap = argparse.ArgumentParser(prog="repostal", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("parse", help="parse addresses to JSON lines")
    p.add_argument("text", nargs="*", help="addresses (default: lines on stdin)")
    p.add_argument("--model", help="bundle directory, model name or Hub repo id")
    p.add_argument("--threads", type=_positive_int, help="default: all available cores")
    d = sub.add_parser("download", help="download a model bundle and print its directory")
    d.add_argument("model", nargs="?")
    for q in (p, d):
        q.add_argument("--revision")
        q.add_argument("--cache-dir")
    a = ap.parse_args(argv)
    try:
        if a.command == "download":
            path = resolve(a.model, revision=a.revision, cache_dir=a.cache_dir)
        else:
            parser = Parser(a.model, revision=a.revision, threads=a.threads, cache_dir=a.cache_dir)
    except (OSError, ValueError) as e:  # no bundle: a message, not a traceback
        ap.exit(1, f"repostal: {e}\n")
    if a.command == "download":
        print(path)
        return
    # an invalid UTF-8 byte in an argument becomes U+FFFD, as on stdin
    texts = [os.fsencode(t).decode("utf-8", "replace") for t in a.text]
    for lines in [texts] if texts else _stdin_lines():
        for i in range(0, len(lines), BATCH):
            for r in parser.parse_batch(lines[i:i + BATCH]):
                print(json.dumps(dataclasses.asdict(r), ensure_ascii=False))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
