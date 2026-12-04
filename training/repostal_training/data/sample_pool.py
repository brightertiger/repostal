"""Pass 1: stream one training file from stdin and keep a bounded, deterministic pool.

A line is kept when either
  * its sampling hash h = xxh64(tagged text, seed 0) is below RATE * 2**64 (a Bernoulli
    sample at RATE, the same for every stratum), or
  * it is among the BOTTOM_K smallest h of its stratum (country, language) in this file,
    so that small strata are kept whole or nearly whole.
Within a stratum the union of both is "every line with h below some threshold", so taking
the n smallest h later is a uniform sample of that stratum.

Writes <out>.bern.tsv (Bernoulli lines, as read), <out>.bottom.tsv (bottom-k lines) and
<out>.counts.tsv (full per-stratum line counts). Lines are never modified.
Usage: <stream> | python -m repostal_training.data.sample_pool OUTPREFIX SOURCE_NAME [RATE] [BOTTOM_K]
"""
import heapq
import sys
import time

import xxhash

out = sys.argv[1]
source = sys.argv[2]
RATE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
BOTTOM_K = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
THRESH = int(RATE * 2**64)

h64 = xxhash.xxh64_intdigest
counts = {}
heaps = {}  # stratum -> heap of (-h, line)
bad = 0
n = 0
t0 = time.time()
inp = sys.stdin.buffer
with open(out + ".bern.tsv", "wb") as bern:
    for line in inp:
        n += 1
        if not line.endswith(b"\n"):  # last line of a byte-capped stream
            bad += 1
            continue
        parts = line.split(b"\t", 2)
        if len(parts) != 3:
            bad += 1
            continue
        key = (parts[1], parts[0])  # (country, language)
        h = h64(parts[2])
        c = counts.get(key)
        if c is None:
            counts[key] = 1
            heaps[key] = hp = []
        else:
            counts[key] = c + 1
            hp = heaps[key]
        if h < THRESH:
            bern.write(line)
        if len(hp) < BOTTOM_K:
            heapq.heappush(hp, (-h, line))
        elif -hp[0][0] > h:
            heapq.heapreplace(hp, (-h, line))
        if n % 20_000_000 == 0:
            print(f"{source} {n} lines {time.time()-t0:.0f}s strata={len(counts)}", file=sys.stderr, flush=True)

with open(out + ".bottom.tsv", "wb") as f:
    for key, hp in heaps.items():
        for _, line in hp:
            f.write(line)
with open(out + ".counts.tsv", "w") as f:
    for (cc, lang), c in sorted(counts.items(), key=lambda kv: -kv[1]):
        f.write(f"{source}\t{cc.decode(errors='replace')}\t{lang.decode(errors='replace')}\t{c}\n")
print(f"DONE {source} lines={n} bad={bad} strata={len(counts)} secs={time.time()-t0:.0f}", file=sys.stderr, flush=True)
