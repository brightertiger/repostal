"""Compare the 2017 and Senzing label conventions on addresses present in both sets.

python -m repostal_training.data.conventions POOL_DIR OUT.json
For every address text (casefolded tokens, separators removed) found in both the 2017
pool and the Senzing pool, compare the labels token by token. Output: per country and
2017 label, how often each Senzing label was given to the same token.
"""
import collections
import glob
import json
import sys

pool, out = sys.argv[1], sys.argv[2]


def parse(line):
    p = line.rstrip(b"\r\n").split(b"\t", 2)
    if len(p) != 3:
        return None
    toks, labs = [], []
    for t in p[2].split(b" "):
        i = t.rfind(b"/")
        lab = t[i + 1:]
        if lab in (b"FSEP", b"SEP"):
            continue
        toks.append(t[:i]); labs.append(lab.decode())
    return p[1].decode(), b" ".join(toks).decode("utf-8", "replace").casefold(), labs


ia = {}
for fn in glob.glob(f"{pool}/ia_*[mn].tsv"):
    for line in open(fn, "rb"):
        r = parse(line)
        if r:
            ia.setdefault(r[1], (r[0], r[2]))
print("2017 addresses", len(ia), flush=True)
pair = collections.Counter()
lines_cmp = collections.Counter()
seen = set()
for fn in glob.glob(f"{pool}/sz_*[mn].tsv"):
    for line in open(fn, "rb"):
        r = parse(line)
        if not r or r[1] not in ia or r[1] in seen:
            continue
        seen.add(r[1])
        cc, labs17 = ia[r[1]]
        if len(labs17) != len(r[2]):
            continue
        lines_cmp[cc] += 1
        for a, b in zip(labs17, r[2]):
            pair[(cc, a, b)] += 1
print("matched addresses", len(seen), flush=True)
per = collections.defaultdict(collections.Counter)
glob_ = collections.defaultdict(collections.Counter)
for (cc, a, b), n in pair.items():
    per[f"{cc}|{a}"][b] += n
    glob_[a][b] += n
json.dump({"matched_lines_by_cc": lines_cmp, "global": glob_, "per_cc": per}, open(out, "w"), indent=0)
for a, c in sorted(glob_.items(), key=lambda kv: -sum(kv[1].values())):
    tot = sum(c.values())
    print(a, tot, [(b, round(n / tot, 3)) for b, n in c.most_common(4)])
