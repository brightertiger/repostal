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

from .lines import SEPARATORS, address_key, parse_tokens, split_line


def parse(line):
    """One pool line (bytes) -> (country, address key, labels of its words), or None."""
    p = split_line(line.rstrip(b"\r\n"))
    if p is None:
        return None
    _, cc, tagged = p
    # space + "cut": the committed relabel_2017.json was made with this reading. An empty
    # token (two spaces in a row) counts as a word with the label "", so such a line does not
    # match the same address with single spaces, unlike in build_splits.
    toks = parse_tokens(tagged, split="space", bare="cut")
    return cc.decode(), address_key(toks), [label.decode() for _, label in toks if label not in SEPARATORS]


def pool_lines(pool, prefix):
    for fn in glob.glob(f"{pool}/{prefix}_*[mn].tsv"):  # *.bottom.tsv and *.bern.tsv
        with open(fn, "rb") as f:
            for line in f:
                r = parse(line)
                if r:
                    yield r


def compare(pool):
    """(lines compared per country, {(country, 2017 label, Senzing label): tokens})."""
    ia = {}
    for cc, key, labels in pool_lines(pool, "ia"):
        ia.setdefault(key, (cc, labels))
    print("2017 addresses", len(ia), flush=True)
    pair = collections.Counter()
    lines_cmp = collections.Counter()
    seen = set()
    for _, key, labels in pool_lines(pool, "sz"):
        if key not in ia or key in seen:
            continue
        seen.add(key)
        cc, labs17 = ia[key]
        if len(labs17) != len(labels):
            continue
        lines_cmp[cc] += 1
        for a, b in zip(labs17, labels):
            pair[(cc, a, b)] += 1
    print("matched addresses", len(seen), flush=True)
    return lines_cmp, pair


def main():
    pool, out = sys.argv[1], sys.argv[2]
    lines_cmp, pair = compare(pool)
    per = collections.defaultdict(collections.Counter)
    glob_ = collections.defaultdict(collections.Counter)
    for (cc, a, b), n in pair.items():
        per[f"{cc}|{a}"][b] += n
        glob_[a][b] += n
    with open(out, "w") as f:
        json.dump({"matched_lines_by_cc": lines_cmp, "global": glob_, "per_cc": per}, f, indent=0)
    for a, c in sorted(glob_.items(), key=lambda kv: -sum(kv[1].values())):
        tot = sum(c.values())
        print(a, tot, [(b, round(n / tot, 3)) for b, n in c.most_common(4)])


if __name__ == "__main__":
    main()
