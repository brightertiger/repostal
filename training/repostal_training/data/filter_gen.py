"""Filter the data generator's training shards (licence and real-address-set leak).

python -m repostal_training.data.filter_gen GEN_OUT_DIR WORK_DIR OUT_DIR REAL_RAW.jsonl   (datagen's venv: h3, pyarrow)

Drops every line whose provenance licence is LicenseRef-Proprietary, and every line
whose record is in the real-address test set (REAL_RAW.jsonl: the set's
overture_raw.jsonl, rows {id, lat, lon}) or lies in one of its H3 resolution-5 cells
(Overture rows by bbox centre from WORK/raw/*_by_cc, GeoNames rows by gid from
WORK/tables/places.tsv).
Writes OUT_DIR/all/train-wK-NNN.tsv.gz (kept training lines), OUT_DIR/noplaces/...
(the same without overture-places lines) and OUT_DIR/filter.json (counts). The
generator's held-out lines become the fresh test set in repostal_training.data.build_sets
(same licence filter).
"""
import collections
import glob
import gzip
import json
import os
import sys

import h3
import pyarrow.parquet as pq

H3_RES = 5


def cells_and_ids(real_raw):
    """The H3 cells and the record ids of the real-address test set."""
    with open(real_raw, encoding="utf-8") as f:
        test = [json.loads(l) for l in f]
    return {h3.latlng_to_cell(r["lat"], r["lon"], H3_RES) for r in test}, {r["id"] for r in test}


def records_in_cells(work, cells):
    """Ids of the generator's source records (Overture and GeoNames) that lie in the cells."""
    bad = set()
    for kind in ("addresses", "places"):
        for f in glob.glob(f"{work}/raw/{kind}_by_cc/*/*.parquet"):
            for r in pq.read_table(f, columns=["id", "bbox"]).to_pylist():
                b = r["bbox"]
                if b and h3.latlng_to_cell((b["ymin"] + b["ymax"]) / 2, (b["xmin"] + b["xmax"]) / 2, H3_RES) in cells:
                    bad.add(r["id"])
    with open(f"{work}/tables/places.tsv", encoding="utf-8") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        gi, la, lo = head.index("gid"), head.index("lat"), head.index("lon")
        for l in fh:
            p = l.rstrip("\n").split("\t")
            if h3.latlng_to_cell(float(p[la]), float(p[lo]), H3_RES) in cells:
                bad.add(p[gi])
    return bad


def filter_shard(f, out, test_ids, bad, st, by_licence):
    """Write the kept lines of one training shard to out/all and out/noplaces; adds to the
    counters st and by_licence."""
    w = f.split("/")[-3]
    n = f.split("-")[-1].split(".")[0]
    with gzip.open(f"{out}/all/train-{w}-{n}.tsv.gz", "wt", encoding="utf-8", compresslevel=6) as fa, \
            gzip.open(f"{out}/noplaces/train-{w}-{n}.tsv.gz", "wt", encoding="utf-8", compresslevel=6) as fn, \
            gzip.open(f, "rt", encoding="utf-8") as ft, \
            gzip.open(f[:-7] + ".prov.tsv.gz", "rt", encoding="utf-8") as fp:
        for line, prov in zip(ft, fp, strict=True):
            src, _ds, lic, rid = prov.rstrip("\n").split("\t")
            st["read"] += 1
            if lic == "LicenseRef-Proprietary":
                st["dropped_proprietary"] += 1
                continue
            if rid in test_ids:
                st["dropped_test_record"] += 1
                continue
            if rid in bad:
                st["dropped_test_cell"] += 1
                continue
            st["kept"] += 1
            by_licence[lic] += 1
            fa.write(line)
            if src != "overture-places":
                st["kept_noplaces"] += 1
                fn.write(line)


def main():
    gen, work, out, real_raw = sys.argv[1:5]
    for d in ("all", "noplaces"):
        os.makedirs(f"{out}/{d}", exist_ok=True)
    test_cells, test_ids = cells_and_ids(real_raw)
    bad = records_in_cells(work, test_cells)
    print("records in test cells", len(bad), flush=True)

    st = collections.Counter()
    by_licence = collections.Counter()
    for f in sorted(glob.glob(f"{gen}/w*/train/train-[0-9][0-9][0-9].tsv.gz")):
        filter_shard(f, out, test_ids, bad, st, by_licence)
        print(f, dict(st), flush=True)

    res = {"train": dict(st), "train_kept_by_licence": dict(by_licence), "test_records": len(test_ids),
           "test_cells": len(test_cells), "records_in_test_cells": len(bad)}
    with open(f"{out}/filter.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
