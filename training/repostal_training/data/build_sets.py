"""Build the test sets (the last step of data preparation).

    python -m repostal_training.data.build_sets [--sets clean noisy1 noisy2 noisy3 fresh real]
        [--heldout data/splits/heldout.tsv] [--pool data/pool] [--gen DATAGEN_OUT]
        [--spike SPIKE_DIR] [--out data/sets]

Paths are relative to the repository root. Rows: {text, labels, words, cc, lang, source}
(noisy3 adds "ops"); the label projection is the crate's (repostal_py.prepare_line).

- clean, noisy1, noisy2: the published held-out lines (repostal_training.data.build_splits) at
  noise level 0, 1 and 2 with seeds 0, 1 and 2; noisy3: the same lines through
  hard_noise.py (seed 3). source: "2017", "senzing" or "both", the published set(s)
  whose pass-1 pool (--pool) holds the line.
- fresh: the data generator's held-out lines (DATAGEN_OUT/w*/heldout/heldout-NNN.tsv.gz,
  in file order) without LicenseRef-Proprietary lines, at level 0, seed 0, ordered by
  xxh64(line, seed 20261203), so a row more or less moves no other row. source from the .prov.tsv.gz beside each file:
  "gen-addresses", "gen-places" or "geonames-short".
- real: the real-address set (SPIKE_DIR/queries.jsonl and
  queries3.jsonl, a later row replacing an earlier one with the same id).

No rendered set rebuilds to the one behind the 2026-12-03 scores (version 1, which has no
"sets_version" in build.json). Version 2 (SETS_VERSION): the renderer keeps Japanese lines with
adjacent kana fields, which it used to drop, so sets gain rows and "the first N rows" are
other rows; and fresh has the order above instead of a list shuffle. noisy1 and noisy2 of the
phase 0 run were also made by the retired Python noise, so their noise draws differ. noisy3
also has its own version, for hard_noise.py (NOISY3_VERSION): 1 had a translit op that damaged
scripts other than Latin, Cyrillic and Greek.
Also writes OUT/build.json: per set, the rows kept and dropped, "sets_version" (not for real,
which is not rendered) and noisy3's "version".
"""
import argparse
import collections
import glob
import gzip
import json
import os

import repostal_py
import xxhash

from .. import REPO

from .hard_noise import noisy_line
from .shuffle_shards import LineReader

PUBLISHED = {"clean": (0, 0), "noisy1": (1, 1), "noisy2": (2, 2)}  # noise level, seed
FRESH_NOISE = (0, 0)
GEN_SOURCE = {"overture-addresses": "gen-addresses", "overture-places": "gen-places", "geonames": "geonames-short"}
SETS_VERSION = 2  # raise it when the renderer or this script changes the rows or their order
FRESH_ORDER_SEED = 20261203
NOISY3_SEED = 3
NOISY3_VERSION = 2  # raise it when hard_noise.py changes the rows; scores compare within a version only


def word_spans(text):
    return [[a, b] for a, b, w in repostal_py.tokenize(text) if w]


def project(line, i, level, seed):
    """A held-out line -> row (without source), or the reason it is dropped."""
    r = repostal_py.prepare_line(line, seed, i, level=level)
    if isinstance(r, str):
        return r
    text, labels = r
    lang, cc = line.split("\t")[0], (line.split("\t") + ["", ""])[1]
    return {"text": text, "labels": list(labels), "words": word_spans(text), "cc": cc, "lang": lang}


def published_sources(heldout, pool):
    """Per held-out line: the published set(s) whose pass-1 pool files hold it. An error when
    a set has no pool files or a line is in none (not the pool the split was made from)."""
    with open(heldout, "rb") as f:
        held = f.readlines()
    want = set(held)
    seen = {"ia": set(), "sz": set()}
    for prefix in seen:
        files = sorted(glob.glob(f"{pool}/{prefix}_*.bern.tsv") + glob.glob(f"{pool}/{prefix}_*.bottom.tsv"))
        if not files:
            raise SystemExit(f"no {prefix}_*.bern.tsv or {prefix}_*.bottom.tsv in {pool} (scripts/run_pool.sh writes them)")
        for fn in files:
            with open(fn, "rb") as f:
                seen[prefix].update(l for l in f if l in want)
    lost = [i for i, l in enumerate(held, 1) if l not in seen["ia"] and l not in seen["sz"]]
    if lost:
        raise SystemExit(f"{len(lost)} of {len(held)} lines of {heldout} are in no pool file of {pool} "
                         f"(first: line {lost[0]}); is it the pool the split was made from?")
    return ["both" if l in seen["ia"] and l in seen["sz"] else "2017" if l in seen["ia"] else "senzing"
            for l in held]


def write_rows(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write((r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)) + "\n")
    os.replace(tmp, path)


def build_published(name, heldout, sources):
    st, rows = collections.Counter(), []
    with LineReader(open(heldout, "rb"), errors="replace") as f:
        for i, line in enumerate(f):
            st["read"] += 1
            if name == "noisy3":
                r = noisy_line(line, i, NOISY3_SEED)
                if not isinstance(r, str):
                    text, labels, ops = r
                    words = word_spans(text)
                    if len(words) != len(labels):
                        r = "word_mismatch"
                    else:
                        lang, cc = line.rstrip("\n").split("\t", 2)[:2]
                        r = {"text": text, "labels": labels, "words": words, "cc": cc, "lang": lang, "ops": ops}
            else:
                r = project(line, i, *PUBLISHED[name])
            if isinstance(r, str):
                st[r] += 1
                continue
            r["source"] = sources[i]
            rows.append(r)
    assert st["read"] == len(sources), (st["read"], len(sources))
    st["kept"] = len(rows)
    return rows, st


def gen_heldout(gen):
    """(line, source) of the generator's held-out lines, licence-filtered, in file order."""
    for fn in sorted(glob.glob(f"{gen}/w*/heldout/heldout-[0-9][0-9][0-9].tsv.gz")):
        with LineReader(gzip.open(fn)) as ft, gzip.open(fn[:-7] + ".prov.tsv.gz", "rt", encoding="utf-8") as fp:
            for line, prov in zip(ft, fp, strict=True):
                src, _dataset, licence, _rid = prov.rstrip("\n").split("\t")
                if licence != "LicenseRef-Proprietary":
                    yield line, GEN_SOURCE.get(src, src)


def build_fresh(gen):
    st, rows = collections.Counter(), []
    for i, (line, src) in enumerate(gen_heldout(gen)):
        st["read"] += 1
        r = project(line, i, *FRESH_NOISE)
        if isinstance(r, str):
            st[r] += 1
            continue
        r["source"] = src
        rows.append((xxhash.xxh64_intdigest(line.encode(), seed=FRESH_ORDER_SEED), json.dumps(r, ensure_ascii=False)))
    rows = [r for _, r in sorted(rows, key=lambda x: x[0])]  # equal lines stay in file order
    st["kept"] = len(rows)
    return rows, st


def build_real(spike):
    q = {}
    for fn in ("queries.jsonl", "queries3.jsonl"):
        with open(f"{spike}/{fn}", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["set"] == "A":
                    q[r["id"]] = r
    return list(q.values()), {"kept": len(q)}


def main():
    ap = argparse.ArgumentParser(prog="python -m repostal_training.data.build_sets")
    ap.add_argument("--sets", nargs="*", default=["clean", "noisy1", "noisy2", "noisy3", "fresh", "real"])
    ap.add_argument("--heldout", default="data/splits/heldout.tsv")
    ap.add_argument("--pool", default="data/pool")
    ap.add_argument("--gen", help="the data generator's output directory (for fresh)")
    ap.add_argument("--spike", help="directory of the real-address set: queries.jsonl and queries3.jsonl (for real)")
    ap.add_argument("--out", default="data/sets")
    a = ap.parse_args()
    at = lambda p: os.path.join(REPO, os.path.expanduser(p))  # noqa: E731
    out = at(a.out)
    os.makedirs(out, exist_ok=True)
    report_path = f"{out}/build.json"
    report = json.load(open(report_path)) if os.path.exists(report_path) else {}
    sources = None
    for name in a.sets:
        if name in PUBLISHED or name == "noisy3":
            if sources is None:
                sources = published_sources(at(a.heldout), at(a.pool))
            rows, st = build_published(name, at(a.heldout), sources)
            st["by_source"] = dict(collections.Counter(r["source"] for r in rows))
            if name == "noisy3":
                st["version"] = NOISY3_VERSION
        elif name == "fresh":
            if not a.gen:
                ap.error("fresh needs --gen")
            rows, st = build_fresh(at(a.gen))
            st["by_source"] = dict(collections.Counter(json.loads(r)["source"] for r in rows))
        elif name == "real":
            if not a.spike:
                ap.error("real needs --spike")
            rows, st = build_real(at(a.spike))
        else:
            ap.error(f"unknown set {name}")
        if name != "real":
            st["sets_version"] = SETS_VERSION
        write_rows(f"{out}/{name}.jsonl", rows)
        report[name] = dict(st)
        with open(report_path, "w") as f:  # after each set: a later one may fail
            json.dump(report, f, indent=1)
        print(name, report[name], flush=True)


if __name__ == "__main__":
    main()
