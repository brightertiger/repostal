# repostal

Address parser: text in, labelled address parts out (house number, road, unit, postcode,
city, state, country, ...), in many languages and scripts, robust to typos and missing
commas. A small transformer runs on CPU with ONNX Runtime; no torch. The weights are
downloaded from the Hugging Face Hub on first use and cached.

## Install

```
pip install repostal
```

## Quickstart

```python
import repostal

parser = repostal.Parser()                     # repostal-small, downloaded once
r = parser.parse("221B Baker Street, London NW1 6XE, UK")
r.to_dict()      # {"house_number": "221B", "road": "Baker Street", "city": "London", ...}
r.get("city")    # "London", or None
r.components     # Component(label, value, start, end, score), in text order
r.truncated      # True if the text was longer than the model reads
parser.labels    # label names, from the model
```

`value` is always `text[start:end]`; a component is a run of words with the same label,
including the separators between them; `score` is the lowest label probability among its
words. `repostal.parse(text)` is a shortcut on a shared default parser.

Models: `Parser("small")` (default, 82 MB), `Parser("large")` (more accurate, slower), or
`Parser("/path/to/bundle")` for a local model directory. Options are keyword-only:
`Parser(model, revision=None, threads=None, cache_dir=None)`.

## Batches and threads

```python
results = parser.parse_batch(texts)            # same order as texts
```

`parse_batch` runs the addresses in parallel on `threads` threads (None: all cores
available to the process). Each address runs alone, so a result never depends on the
rest of the list, and `parse_batch(texts)` equals `[parse(t) for t in texts]`. One
`Parser` can be shared across threads.

## Command line

```
repostal parse "221B Baker Street, London"
repostal parse --model large < addresses.txt   # one address per line in, JSON lines out
repostal download [small|large]                # prints the cached model directory
```

## Results

Four-field accuracy (city, state, country and postcode all right), %, through this
package, beside libpostal on the same rows. noisy3: typing noise training never saw;
fresh: generated addresses from held-out regions; real: 5,000 real places in six text
forms. Details and the rest of the numbers: the model cards and
[docs/results.md](https://github.com/brightertiger/repostal/blob/main/docs/results.md).

<!-- training.score_bundle on each released bundle (small: 20,000 rows per set, large:
5,000; real: all 30,000); libpostal on the small model's rows. Sources in the model cards. -->

| Model | clean | noisy3 | fresh | real (strict / lenient) | ms per address | download |
|---|---:|---:|---:|---:|---:|---:|
| repostal-small (default) | 97.20 | 75.21 | 93.38 | 81.89 / 83.79 | 6.7 | 82 MB |
| repostal-large | 97.94 | 79.86 | 94.34 | 84.19 / 85.77 | 78 | 524 MB |
| libpostal (Senzing model) | 98.66 | 51.84 | 81.92 | 73.31 / 74.45 | 0.18 | |

Median time on one core. libpostal is far faster and better on clean text in its own
training format; repostal is ahead on noisy, generated and real addresses. Japanese real
addresses are a known weak spot (see the model cards).

## Licence

Code: MIT. Weights: CC-BY-4.0, with attribution to OpenStreetMap contributors,
OpenAddresses, GeoNames, libpostal and Senzing (the training data's sources; see the model
cards on the Hub).
