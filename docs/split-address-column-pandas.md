---
description: How to split an address column into street, city, postcode and country in pandas, using the repostal address parser. Messy free-text rows in, one column per part out.
---

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brightertiger/repostal/blob/main/examples/notebooks/split-address-column-pandas.ipynb)

# How to split an address column into street, city, postcode and country in pandas

You have a pandas column of free-text addresses and want one column per part. This page parses the column with repostal and adds the columns, in about ten lines.

```
pip install repostal pandas
```

The model (82 MB) downloads on first use and is cached.

!!! note
    With `tokenizers` 1.0.0, `repostal` 0.2.2 fails on `Parser()` with `AttributeError: 'Tokenizer' object has no attribute 'no_padding'`. Until that is fixed, install `"tokenizers<1"` as well. The output below was produced with tokenizers 0.23.3.

## Sample data

Rows written the way real sheets are: different separators, missing commas, mixed case.

```python
import pandas as pd

df = pd.DataFrame({"address": [
    "221B Baker Street, London NW1 6XE, UK",
    "1600 pennsylvania ave nw washington dc 20500",
    "Flat 4, 12 Rue de la Paix 75002 Paris France",
    "Calle Mayor 5 28013 Madrid Spain",
    "350 5th Ave, New York, NY 10118, USA",
    "Alexanderplatz 1, 10178 Berlin, Germany",
]})
```

## Parse the column

`parse_batch` keeps the order of the input, so the results line up with the rows.

```python
import repostal

parser = repostal.Parser()
results = parser.parse_batch(df["address"].tolist())
results[0].to_dict()
```

```
{'house_number': '221B',
 'road': 'Baker Street',
 'city': 'London',
 'postcode': 'NW1 6XE',
 'country': 'UK'}
```

## One column per part

`to_dict()` keeps the first component of each label. A label a row does not have becomes a missing value.

```python
parts = pd.DataFrame([r.to_dict() for r in results], index=df.index)
parts.columns.tolist()
```

```
['house_number', 'road', 'city', 'postcode', 'country', 'state', 'unit']
```

```python
wanted = ["road", "house_number", "city", "postcode", "country"]
out = df.join(parts.reindex(columns=wanted))
out.drop(columns="address")
```

```
                  road house_number        city postcode  country
0         Baker Street         221B      London  NW1 6XE       UK
1  pennsylvania ave nw         1600  washington    20500      NaN
2       Rue de la Paix           12       Paris    75002   France
3          Calle Mayor            5      Madrid    28013    Spain
4              5th Ave          350    New York    10118      USA
5       Alexanderplatz            1      Berlin    10178  Germany
```

Row 1 has no country in the text, so the column is empty. The parser does not guess one.

## Street as one column

There is no `street` label. The house number comes before the road in London and after it in Madrid, so do not paste the two columns together. Take the span of the original text from the first to the last of those components, using `start` and `end`.

```python
def street(text, r):
    spans = [c for c in r.components if c.label in ("house_number", "road")]
    if not spans:
        return None
    return text[min(c.start for c in spans):max(c.end for c in spans)]

out["street"] = [street(t, r) for t, r in zip(df["address"], results)]
out[["street", "city", "postcode", "country"]]
```

```
                     street        city postcode  country
0         221B Baker Street      London  NW1 6XE       UK
1  1600 pennsylvania ave nw  washington    20500      NaN
2         12 Rue de la Paix       Paris    75002   France
3             Calle Mayor 5      Madrid    28013    Spain
4               350 5th Ave    New York    10118      USA
5          Alexanderplatz 1      Berlin    10178  Germany
```

## Check the confidence

Each component has a `score`, the lowest label probability among its words. Sort by the lowest score in a row to find rows worth a look.

```python
out["min_score"] = [min((c.score for c in r.components), default=0.0) for r in results]
out.sort_values("min_score")[["address", "min_score"]].head(3)
```

```
                                        address  min_score
3              Calle Mayor 5 28013 Madrid Spain   0.998574
1  1600 pennsylvania ave nw washington dc 20500   0.999496
5       Alexanderplatz 1, 10178 Berlin, Germany   0.999497
```

All six rows score high here, so there is nothing to review in this sample. On real data, start with the lowest.

## When this is the wrong tool

If your addresses are already in separate fields, or all follow one fixed template, a regular expression or `str.split` is simpler and faster. The parser costs milliseconds per address; see [repostal vs libpostal](libpostal-alternative.md) for timings.

See also: [Usage](usage.md), [parse international addresses](parse-international-addresses-python.md).
