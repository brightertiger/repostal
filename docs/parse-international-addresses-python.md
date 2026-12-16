---
description: How to parse international addresses in Python without building libpostal. One pip-installed parser reads UK, French, German, Russian, Japanese, Chinese, Brazilian and Arabic addresses in a single batch.
---

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brightertiger/repostal/blob/main/examples/notebooks/parse-international-addresses-python.ipynb)

# How to parse international addresses in Python without building libpostal

You have addresses from several countries and scripts and want labelled parts without compiling a C library. repostal installs with pip, takes no country or language argument, and parses a mixed batch in one call. For a comparison with libpostal, see [repostal vs libpostal](libpostal-alternative.md); this page does not repeat it.

```
pip install repostal "tokenizers<1"
```

The model (82 MB) downloads on first use. The `tokenizers<1` pin works around `repostal` 0.2.2 failing with `'Tokenizer' object has no attribute 'no_padding'` on tokenizers 1.0.0. The output below used tokenizers 0.23.3.

## A mixed batch

```python
addresses = [
    "221B Baker Street, London NW1 6XE, UK",
    "Flat 4, 12 Rue de la Paix 75002 Paris France",
    "Alexanderplatz 1, 10178 Berlin, Germany",
    "Новый Арбат 24, Москва, 119019, Россия",
    "〒150-0002 東京都渋谷区渋谷2-21-1",
    "北京市朝阳区建国门外大街1号 100020",
    "Rua Augusta 1500, Consolação, São Paulo - SP, 01304-001, Brasil",
    "شارع التحرير 10، القاهرة، مصر",
]
```

## Parse them together

```python
import repostal

parser = repostal.Parser()
results = parser.parse_batch(addresses)
for text, r in zip(addresses, results):
    print(text)
    print("   ", r.to_dict())
```

```
221B Baker Street, London NW1 6XE, UK
    {'house_number': '221B', 'road': 'Baker Street', 'city': 'London', 'postcode': 'NW1 6XE', 'country': 'UK'}
Flat 4, 12 Rue de la Paix 75002 Paris France
    {'unit': 'Flat 4', 'house_number': '12', 'road': 'Rue de la Paix', 'postcode': '75002', 'city': 'Paris', 'country': 'France'}
Alexanderplatz 1, 10178 Berlin, Germany
    {'road': 'Alexanderplatz', 'house_number': '1', 'postcode': '10178', 'city': 'Berlin', 'country': 'Germany'}
Новый Арбат 24, Москва, 119019, Россия
    {'road': 'Новый Арбат', 'house_number': '24', 'city': 'Москва', 'postcode': '119019', 'country': 'Россия'}
〒150-0002 東京都渋谷区渋谷2-21-1
    {'postcode': '150-0002', 'state': '東京都', 'city': '渋谷区', 'suburb': '渋谷', 'house_number': '2-21-1'}
北京市朝阳区建国门外大街1号 100020
    {'city': '北京市', 'city_district': '朝阳区', 'road': '建国门外大街', 'house_number': '1号', 'postcode': '100020'}
Rua Augusta 1500, Consolação, São Paulo - SP, 01304-001, Brasil
    {'road': 'Rua Augusta', 'house_number': '1500', 'city_district': 'Consolação', 'city': 'São Paulo', 'state': 'SP', 'postcode': '01304-001', 'country': 'Brasil'}
شارع التحرير 10، القاهرة، مصر
    {'road': 'شارع التحرير 10', 'city': 'القاهرة', 'country': 'مصر'}
```

Values are the text as written, in the original script. Nothing is translated or normalised.

Read the output with care. The Arabic row has the house number inside `road` (`شارع التحرير 10`). The Japanese row has no `road`; the labels are the ones libpostal uses, and a Japanese address is often split differently from a Western one. Check a sample of your own data before relying on it. The [usage page](usage.md#known-weak-spots) lists the known weak spots, including Japanese.

## Every component, with offsets and scores

`value` is always `text[start:end]`, so you can slice the original string. `score` is the lowest label probability among the component's words.

```python
r = results[3]
for c in r.components:
    print(c.label, repr(c.value), c.start, c.end, round(c.score, 3))
```

```
road 'Новый Арбат' 0 11 0.555
house_number '24' 12 14 0.6
city 'Москва' 16 22 0.996
postcode '119019' 24 30 1.0
country 'Россия' 32 38 1.0
```

The low scores on the road and house number mark the part the model was least sure about.

## Into a table

```python
import pandas as pd

table = pd.DataFrame([r.to_dict() for r in results])
table.insert(0, "address", addresses)
table[["address", "road", "house_number", "city", "postcode", "country"]]
```

See [split an address column in pandas](split-address-column-pandas.md) for the column workflow. `Parser("large")` is more accurate and slower, and downloads 524 MB the first time; the call is the same.

## When this is the wrong tool

If you need address normalisation or expansion (`expand_address` in libpostal), or the lowest per-address latency, repostal does not do that or is slower; see [when to stay with libpostal](libpostal-alternative.md#when-to-stay-with-libpostal).
