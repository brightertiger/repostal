"""Pass 2: from the pass-1 pool, draw the stratified training sample and held-out set.

* Stratum = (country, language), population = full line counts from pass 1 summed over
  all source files.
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

import numpy as np
import xxhash

pool, outd = sys.argv[1], sys.argv[2]
TRAIN_N = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000_000
HELD_N = int(sys.argv[4]) if len(sys.argv) > 4 else 200_000
FLOOR_T, FLOOR_H = 200, 20
HELD_PCT = 5

pop = collections.Counter()
src_pop = collections.Counter()
for fn in glob.glob(f"{pool}/*.counts.tsv"):
    for l in open(fn, encoding="utf-8"):
        src, cc, lang, c = l.rstrip("\n").split("\t")
        pop[(cc, lang)] += int(c)
        src_pop[src] += int(c)
strata = {k: i for i, k in enumerate(sorted(pop))}
print("strata", len(strata), "population", sum(pop.values()), dict(src_pop), flush=True)

files = sorted(glob.glob(f"{pool}/*.bern.tsv") + glob.glob(f"{pool}/*.bottom.tsv"))
h64 = xxhash.xxh64_intdigest
from array import array
F, OFF, H, S, R = array("H"), array("Q"), array("Q"), array("I"), array("b")
bad = 0
for fi, fn in enumerate(files):
    off = 0
    with open(fn, "rb") as f:
        for line in f:
            o = off
            off += len(line)
            p = line.split(b"\t", 2)
            if len(p) != 3:
                bad += 1
                continue
            key = (p[1].decode("utf-8", "replace"), p[0].decode("utf-8", "replace"))
            sid = strata.get(key)
            if sid is None:
                bad += 1
                continue
            words = []
            for t in p[2].split():
                i = t.rfind(b"/")
                lab = t[i + 1:]
                if lab != b"FSEP" and lab != b"SEP":
                    words.append(t[:i])
            addr = b" ".join(words).decode("utf-8", "replace").casefold().encode()
            F.append(fi); OFF.append(o); H.append(h64(p[2])); S.append(sid)
            R.append(h64(addr, seed=7) % 100 < HELD_PCT)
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

total = sum(pop.values())
names = sorted(pop)
pick = {}
alloc_rows = []
for region, N, floor in (("heldout", HELD_N, FLOOR_H), ("train", TRAIN_N, FLOOR_T)):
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

os.makedirs(outd, exist_ok=True)
handles = [open(fn, "rb") for fn in files]
for region, sel in pick.items():
    lines = []
    for i in sel:
        fh = handles[F[i]]
        fh.seek(int(OFF[i]))
        lines.append(fh.readline())
    # Output order: by a hash independent of the selection hash. (Ordering by the
    # selection hash, as a first version did, clusters lines by stratum size.)
    lines.sort(key=lambda l: h64(l, seed=99))
    with open(f"{outd}/{region}.tsv", "wb") as out:
        out.writelines(lines)
with open(f"{outd}/allocation.tsv", "w") as f:
    f.write("region\tcountry\tlanguage\tpopulation\tavailable\ttaken\n")
    for r in alloc_rows:
        f.write("\t".join(map(str, r)) + "\n")
json.dump({"population": sum(pop.values()), "by_source": dict(src_pop), "strata": len(names),
           "pool_lines": int(len(H)), "train": int(len(pick["train"])), "heldout": int(len(pick["heldout"])),
           "heldout_hash_pct": HELD_PCT, "floors": [FLOOR_T, FLOOR_H]},
          open(f"{outd}/splits.json", "w"), indent=1)
print("DONE", flush=True)
