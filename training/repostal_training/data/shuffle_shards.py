"""Shuffle line files into K gzip shards (in memory; the generated set is small).

python -m repostal_training.data.shuffle_shards OUT_DIR K SEED IN.tsv.gz...
The loader reads files round-robin from the top and never shuffles, and the generator's
shards are grouped by country and source, so they must be shuffled before training.
"""
import gzip
import io
import os
import random
import sys


class LineReader(io.TextIOWrapper):
    """Tagged lines (str) of a binary file, ended by "\\n" only, as build_splits.py reads them:
    a lone "\\r" stays inside its line, where text mode would cut the line in two. A final
    "\\r\\n" becomes "\\n". For iteration, readline and readlines; read() translates nothing."""

    def __init__(self, raw, errors="strict"):
        super().__init__(raw, encoding="utf-8", errors=errors, newline="\n")

    def readline(self, size=-1):  # iteration and readlines call it too
        line = super().readline(size)
        return line[:-2] + "\n" if line.endswith("\r\n") else line


def shuffle_shards(out, k, seed, files):
    lines = []
    for f in sorted(files):
        with LineReader(gzip.open(f)) as fh:
            lines += fh.readlines()
    random.Random(seed).shuffle(lines)
    os.makedirs(out, exist_ok=True)
    for i in range(k):
        with gzip.open(f"{out}/shard-{i:03d}.tsv.gz", "wt", encoding="utf-8", compresslevel=6) as fo:
            fo.writelines(lines[i::k])
    print(out, len(lines), "lines in", k, "shards")


def main():
    shuffle_shards(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])


if __name__ == "__main__":
    main()
