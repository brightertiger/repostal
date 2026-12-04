"""Shuffle line files into K gzip shards (in memory; the generated set is small).

python -m repostal_training.data.shuffle_shards OUT_DIR K SEED IN.tsv.gz...
The loader reads files round-robin from the top and never shuffles, and the generator's
shards are grouped by country and source, so they must be shuffled before training.
"""
import gzip
import os
import random
import sys

out, k, seed, files = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
lines = []
for f in sorted(files):
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        lines += fh.readlines()
random.Random(seed).shuffle(lines)
os.makedirs(out, exist_ok=True)
for i in range(k):
    with gzip.open(f"{out}/shard-{i:03d}.tsv.gz", "wt", encoding="utf-8", compresslevel=6) as fo:
        fo.writelines(lines[i::k])
print(out, len(lines), "lines in", k, "shards")
