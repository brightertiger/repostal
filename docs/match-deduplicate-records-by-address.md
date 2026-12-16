---
description: How to match or deduplicate customer records by address in Python. Parse addresses written differently in two tables with repostal, build a key from normalised parts, and join on it with pandas.
---

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brightertiger/repostal/blob/main/examples/notebooks/match-deduplicate-records-by-address.ipynb)

# How to match or deduplicate customer records by address in Python

Two tables hold the same customers, but the addresses are written differently, so an exact string join finds nothing. This page parses both columns with repostal, builds a key from normalised parts, and joins on it.

```
pip install repostal pandas "tokenizers<1"
```

The model (82 MB) downloads on first use. The `tokenizers<1` pin works around `repostal` 0.2.2 failing on tokenizers 1.0.0; the output below used 0.23.3.

## Two tables, addresses written differently

```python
import pandas as pd

crm = pd.DataFrame({
    "id": ["c1", "c2", "c3", "c4"],
    "name": ["A. Rahman", "J. Smith", "M. Rossi", "P. Novak"],
    "address": [
        "221B Baker Street, London NW1 6XE, UK",
        "350 5th Ave, New York, NY 10118, USA",
        "Via del Corso 18, 00186 Roma, Italia",
        "Alexanderplatz 1, 10178 Berlin, Germany",
    ],
})
billing = pd.DataFrame({
    "invoice": ["b101", "b102", "b103", "b104"],
    "address": [
        "221b baker st london nw16xe",
        "350 Fifth Avenue New York NY 10118",
        "Via del Corso, 18 - 00186 Roma",
        "12 Rue de la Paix 75002 Paris France",
    ],
})
```

## Parse both

```python
import repostal

parser = repostal.Parser()

def parse_col(s):
    return pd.DataFrame([r.to_dict() for r in parser.parse_batch(s.tolist())], index=s.index)

crm_p = crm.join(parse_col(crm["address"]))
bill_p = billing.join(parse_col(billing["address"]))
```

```python
bill_p[["invoice", "house_number", "road", "city", "postcode"]]
```

```
  invoice house_number            road      city postcode
0    b101         221b        baker st    london   nw16xe
1    b102          350    Fifth Avenue  New York    10118
2    b103   18 - 00186   Via del Corso      Roma      NaN
3    b104           12  Rue de la Paix     Paris    75002
```

Row 2 of the billing table is a parse miss: the postcode `00186` was read as part of the house number.

## Build a key from normalised parts

Use the parts that survive different writing: house number and postcode, lower-cased with spaces and punctuation removed. The road is left out on purpose. `St` and `Street`, or `5th` and `Fifth`, would not match, and repostal does not expand abbreviations.

```python
def norm(s):
    return s.fillna("").str.lower().str.replace(r"[^0-9a-z]", "", regex=True)

for d in (crm_p, bill_p):
    d["key"] = norm(d["house_number"]) + "|" + norm(d["postcode"])
    d.loc[d["house_number"].isna() | d["postcode"].isna(), "key"] = None
```

```python
crm_p[["id", "key"]]
```

```
   id          key
0  c1  221b|nw16xe
1  c2    350|10118
2  c3     18|00186
3  c4      1|10178
```

```python
bill_p[["invoice", "key"]]
```

```
  invoice          key
0    b101  221b|nw16xe
1    b102    350|10118
2    b103          NaN
3    b104     12|75002
```

## Join on the key

```python
matched = crm_p.merge(bill_p, on="key", how="inner", suffixes=("_crm", "_bill"))
matched[["id", "name", "invoice", "address_crm", "address_bill"]]
```

```
  id       name invoice                            address_crm  \
0  c1  A. Rahman    b101  221B Baker Street, London NW1 6XE, UK
1  c2   J. Smith    b102   350 5th Ave, New York, NY 10118, USA

                         address_bill
0         221b baker st london nw16xe
1  350 Fifth Avenue New York NY 10118
```

Two of four invoices matched, across different spellings of street, case and spacing of the postcode.

## Look at what did not match

The two unmatched invoices are b103 and b104. b104 has no counterpart in the CRM table. `b103` is the Rome customer `c3`, missed because of the parse error above. Review unmatched rows by hand; a match key never replaces that.

## Deduplicate inside one table

The same key finds repeats. Here the two tables are stacked so the repeats show.

```python
dups = pd.concat([crm_p[["id", "address", "key"]], bill_p[["invoice", "address", "key"]].rename(columns={"invoice": "id"})])
dups = dups.dropna(subset=["key"])
dups[dups.duplicated("key", keep=False)].sort_values("key")[["key", "id", "address"]]
```

```
           key    id                                address
0  221b|nw16xe    c1  221B Baker Street, London NW1 6XE, UK
0  221b|nw16xe  b101            221b baker st london nw16xe
1    350|10118    c2   350 5th Ave, New York, NY 10118, USA
1    350|10118  b102     350 Fifth Avenue New York NY 10118
```

## When this is the wrong tool

House number plus postcode is a weak key: two flats in one building share it, and it fails when the parser misses a part. For a fuller match you need unit numbers, fuzzy matching on the road, or a record-linkage library; repostal only supplies the parts. It has no address normalisation (see [what repostal does not do](libpostal-alternative.md#what-repostal-does-not-do)).
