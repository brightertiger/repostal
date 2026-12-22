"""Pass 2: from the pass-1 pool, draw the stratified training sample and held-out set.

* Stratum = (country, language), population = the lines pass 1 read, summed over all source
  files. For a byte-capped source (most 2017 files, see scripts/run_pool.sh) that is the
  count of the prefix read, not of the whole file.
* Address identity = the line's word tokens (labels and separators removed), casefolded.
  Its hash puts every address in exactly one region: held-out (5 % of the hash space)
  or train (the rest), so no address is in both sets.
* Allocation: proportional to population, with a floor (train 200, held-out 20 lines,
  or the whole stratum if smaller), capped by what the pool holds.
* Within a stratum, lines with the smallest sampling hash (pass 1's) are taken, which
  is a uniform sample of the stratum (see sample_pool.py).

Usage: python -m repostal_training.data.build_splits POOL_DIR OUT_DIR [TRAIN_N] [HELDOUT_N]
"""
import collections
import glob
import json
import os
import sys
from array import array

import numpy as np
import xxhash

from .lines import HELD_PCT, HELD_SEED, SAMPLE_SEED, address_key, parse_tokens, split_line

TRAIN_N, HELD_N = 10_000_000, 200_000
FLOOR_T, FLOOR_H = 200, 20
ORDER_SEED = 99  # output order

h64 = xxhash.xxh64_intdigest


def split_key(tagged):
    """The address key of a line's tagged text (bytes) that decides its region."""
    # whitespace + "cut": the published split was made with this reading of malformed tokens,
    # so another one would move lines between train and held-out.
    return address_key(parse_tokens(tagged, split="whitespace", bare="cut"))


def bucket(key):
    """0 to 99; below HELD_PCT is held out."""
    return h64(key.encode(), seed=HELD_SEED) % 100


def read_population(pool):
    """Lines read by pass 1, per stratum (country, language) and per source."""
    pop = collections.Counter()
    src_pop = collections.Counter()
    for fn in glob.glob(f"{pool}/*.counts.tsv"):
        with open(fn, encoding="utf-8") as f:
            for l in f:
                src, cc, lang, c = l.rstrip("\n").split("\t")
                pop[(cc, lang)] += int(c)
                src_pop[src] += int(c)
    return pop, src_pop


def index_pool(files, strata):
    """The pool's lines without repeats, sorted by (stratum, sampling hash), as arrays: file
    index, byte offset, sampling hash, stratum id, in the held-out region."""
    F, OFF, H, S, R = array("H"), array("Q"), array("Q"), array("I"), array("b")
    bad = 0
    for fi, fn in enumerate(files):
        off = 0
        with open(fn, "rb") as f:
            for line in f:
                o = off
                off += len(line)
                p = split_line(line)
                if p is None:
                    bad += 1
                    continue
                lang, cc, tagged = p
                sid = strata.get((cc.decode("utf-8", "replace"), lang.decode("utf-8", "replace")))
                if sid is None:
                    bad += 1
                    continue
                F.append(fi); OFF.append(o); H.append(h64(tagged, seed=SAMPLE_SEED)); S.append(sid)
                R.append(bucket(split_key(tagged)) < HELD_PCT)
        print("read", fn, len(H), flush=True)
    F = np.frombuffer(F, np.uint16); OFF = np.frombuffer(OFF, np.uint64); H = np.frombuffer(H, np.uint64)
    S = np.frombuffer(S, np.uint32); R = np.frombuffer(R, np.int8).astype(bool)
    # dedupe identical lines (same stratum and sampling hash)
    order = np.lexsort((H, S))
    F, OFF, H, S, R = F[order], OFF[order], H[order], S[order], R[order]
    keep = np.ones(len(H), bool)
    keep[1:] = (H[1:] != H[:-1]) | (S[1:] != S[:-1])
    F, OFF, H, S, R = F[keep], OFF[keep], H[keep], S[keep], R[keep]
    print("pool lines", len(H), "after dedupe; bad", bad, flush=True)
    return F, OFF, H, S, R


def allocate(pop, S, R, train_n, held_n):
    """Per region, the indices of the lines taken; and the rows of allocation.tsv."""
    total = sum(pop.values())
    names = sorted(pop)
    pick = {}
    alloc_rows = []
    for region, N, floor in (("heldout", held_n, FLOOR_H), ("train", train_n, FLOOR_T)):
        m = R if region == "heldout" else ~R
        idx = np.nonzero(m)[0]  # already sorted by (S, H)
        s_sub = S[idx]
        bounds = np.searchsorted(s_sub, np.arange(len(names) + 1))
        chosen = []
        for sid, key in enumerate(names):
            a, b = bounds[sid], bounds[sid + 1]
            avail = b - a
            want = max(round(N * pop[key] / total), min(floor, pop[key]))
            n = min(want, avail)
            chosen.append(idx[a:a + n])
            alloc_rows.append((region, key[0], key[1], pop[key], int(avail), int(n)))
        pick[region] = np.concatenate(chosen)
        print(region, "lines", len(pick[region]), flush=True)
    return pick, alloc_rows


def write_region(path, sel, handles, F, OFF):
    lines = []
    for i in sel:
        fh = handles[F[i]]
        fh.seek(int(OFF[i]))
        lines.append(fh.readline())
    # Output order: by a hash independent of the selection hash. (Ordering by the
    # selection hash, as a first version did, clusters lines by stratum size.)
    lines.sort(key=lambda l: h64(l, seed=ORDER_SEED))
    with open(path, "wb") as out:
        out.writelines(lines)


def build(pool, outd, train_n=TRAIN_N, held_n=HELD_N):
    pop, src_pop = read_population(pool)
    strata = {k: i for i, k in enumerate(sorted(pop))}
    print("strata", len(strata), "population", sum(pop.values()), dict(src_pop), flush=True)
    files = sorted(glob.glob(f"{pool}/*.bern.tsv") + glob.glob(f"{pool}/*.bottom.tsv"))
    F, OFF, H, S, R = index_pool(files, strata)
    pick, alloc_rows = allocate(pop, S, R, train_n, held_n)

    os.makedirs(outd, exist_ok=True)
    handles = [open(fn, "rb") for fn in files]
    for region, sel in pick.items():
        write_region(f"{outd}/{region}.tsv", sel, handles, F, OFF)
    for fh in handles:
        fh.close()
    with open(f"{outd}/allocation.tsv", "w") as f:
        f.write("region\tcountry\tlanguage\tpopulation\tavailable\ttaken\n")
        for r in alloc_rows:
            f.write("\t".join(map(str, r)) + "\n")
    with open(f"{outd}/splits.json", "w") as f:
        json.dump({"population": sum(pop.values()), "by_source": dict(src_pop), "strata": len(strata),
                   "pool_lines": int(len(H)), "train": int(len(pick["train"])), "heldout": int(len(pick["heldout"])),
                   "heldout_hash_pct": HELD_PCT, "floors": [FLOOR_T, FLOOR_H]}, f, indent=1)
    print("DONE", flush=True)


def main():
    pool, outd = sys.argv[1], sys.argv[2]
    train_n = int(sys.argv[3]) if len(sys.argv) > 3 else TRAIN_N
    held_n = int(sys.argv[4]) if len(sys.argv) > 4 else HELD_N
    build(pool, outd, train_n, held_n)


if __name__ == "__main__":
    main()
