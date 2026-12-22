"""Pass 1: stream one training file from stdin and keep a bounded, deterministic pool.

A line is kept when either
  * its sampling hash h = xxh64(tagged text, seed 0) is below RATE * 2**64 (a Bernoulli
    sample at RATE, the same for every stratum), or
  * it is among the BOTTOM_K smallest h of its stratum (country, language) in this file,
    so that small strata are kept whole or nearly whole.
Within a stratum the union of both is "every line with h below some threshold", so taking
the n smallest h later is a uniform sample of that stratum.

Writes <out>.bern.tsv (Bernoulli lines, as read), <out>.bottom.tsv (bottom-k lines) and
<out>.counts.tsv (per-stratum counts of all lines read). Lines are never modified.
Usage: <stream> | python -m repostal_training.data.sample_pool OUTPREFIX SOURCE_NAME [RATE] [BOTTOM_K]
"""
import heapq
import sys
import time

import xxhash

from .lines import SAMPLE_RATE, SAMPLE_SEED, split_line

BOTTOM_K = 1000  # as in scripts/run_pool.sh and the Rust port (native/repostal-data)


def sample(inp, out, source, rate=SAMPLE_RATE, bottom_k=BOTTOM_K):
    """Sample the lines of the binary stream inp into the three files of prefix out."""
    thresh = int(rate * 2**64)
    h64 = xxhash.xxh64_intdigest
    counts = {}
    heaps = {}  # stratum -> heap of (-h, line)
    bad = 0
    n = 0
    t0 = time.time()
    with open(out + ".bern.tsv", "wb") as bern:
        for line in inp:
            n += 1
            if not line.endswith(b"\n"):  # last line of a byte-capped stream
                bad += 1
                continue
            parts = split_line(line)
            if parts is None:
                bad += 1
                continue
            lang, cc, tagged = parts
            key = (cc, lang)
            h = h64(tagged, seed=SAMPLE_SEED)
            c = counts.get(key)
            if c is None:
                counts[key] = 1
                heaps[key] = hp = []
            else:
                counts[key] = c + 1
                hp = heaps[key]
            if h < thresh:
                bern.write(line)
            if len(hp) < bottom_k:
                heapq.heappush(hp, (-h, line))
            elif -hp[0][0] > h:
                heapq.heapreplace(hp, (-h, line))
            if n % 20_000_000 == 0:
                print(f"{source} {n} lines {time.time()-t0:.0f}s strata={len(counts)}", file=sys.stderr, flush=True)

    with open(out + ".bottom.tsv", "wb") as f:
        for hp in heaps.values():
            for _, line in hp:
                f.write(line)
    with open(out + ".counts.tsv", "w") as f:
        for (cc, lang), c in sorted(counts.items(), key=lambda kv: -kv[1]):
            f.write(f"{source}\t{cc.decode(errors='replace')}\t{lang.decode(errors='replace')}\t{c}\n")
    print(f"DONE {source} lines={n} bad={bad} strata={len(counts)} secs={time.time()-t0:.0f}", file=sys.stderr, flush=True)


def main():
    out, source = sys.argv[1], sys.argv[2]
    rate = float(sys.argv[3]) if len(sys.argv) > 3 else SAMPLE_RATE
    bottom_k = int(sys.argv[4]) if len(sys.argv) > 4 else BOTTOM_K
    sample(sys.stdin.buffer, out, source, rate, bottom_k)


if __name__ == "__main__":
    main()
