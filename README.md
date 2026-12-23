# repostal

[![PyPI](https://img.shields.io/pypi/v/repostal)](https://pypi.org/project/repostal/)
[![npm](https://img.shields.io/npm/v/repostal)](https://www.npmjs.com/package/repostal)
[![test](https://github.com/brightertiger/repostal/actions/workflows/test.yml/badge.svg)](https://github.com/brightertiger/repostal/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/brightertiger/repostal/blob/main/LICENSE)
[![repostal-small](https://img.shields.io/badge/Hugging%20Face-repostal--small-yellow)](https://huggingface.co/brightertiger/repostal-small)
[![repostal-large](https://img.shields.io/badge/Hugging%20Face-repostal--large-yellow)](https://huggingface.co/brightertiger/repostal-large)

Documentation: <https://brightertiger.github.io/repostal/>

Address parser for Python and Node.js, and a libpostal alternative: it splits international
street addresses into labelled parts (house number, road, unit, postcode, city, state,
country, ...), in many languages and scripts, robust to typos and missing commas. It
installs with pip on Windows, macOS and Linux, with nothing to compile, and has a Node.js
package on npm.

It runs locally with no API calls: the model is downloaded once from the Hugging Face Hub
and cached, then it works offline. A small transformer runs on CPU with ONNX Runtime; no
torch. It emits the same labels as libpostal's parser, without building a C library or
downloading libpostal's ~2 GB of data.

Use it when:

- libpostal will not install, on Windows or elsewhere, and you want `pip install` instead
- you need to parse international street addresses into parts in Python
- you need an address parser for Node.js that works offline once the model is cached
- addresses must not be sent to an API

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

## Tutorials

- [Split an address column into street, city, postcode and country in pandas](https://brightertiger.github.io/repostal/split-address-column-pandas/) ([notebook](examples/notebooks/split-address-column-pandas.ipynb))
- [Parse international addresses in Python without building libpostal](https://brightertiger.github.io/repostal/parse-international-addresses-python/) ([notebook](examples/notebooks/parse-international-addresses-python.ipynb))
- [Parse international addresses in Node.js without building libpostal](https://brightertiger.github.io/repostal/parse-addresses-nodejs/) ([script](examples/node/parse-addresses.mjs))
- [Split an address column in a CSV file with Node.js](https://brightertiger.github.io/repostal/split-address-csv-nodejs/) ([script](examples/node/split-address-csv.mjs))
- [Match or deduplicate customer records by address](https://brightertiger.github.io/repostal/match-deduplicate-records-by-address/) ([notebook](examples/notebooks/match-deduplicate-records-by-address.ipynb))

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

## JavaScript

```
npm install repostal
```

```js
import { Parser } from "repostal";

const parser = await Parser.load();            // or Parser.load("large"), or a bundle directory
const r = await parser.parse("221B Baker Street, London NW1 6XE, UK");
r.toDict();      // { house_number: "221B", road: "Baker Street", city: "London", ... }
await parser.parseBatch(texts);
```

The npm package (Node.js 22 or later, source in [js/](https://github.com/brightertiger/repostal/tree/main/js))
runs the same models at the same pinned revisions and gives the same components, with
`start` and `end` in code points as in Python. It uses the same Hugging Face Hub cache, so
Python and JavaScript share one copy of a model. `npx repostal parse ...` and
`npx repostal download ...` work as the Python command does. It runs where both of its
native dependencies have builds (Linux x64 and arm64 with glibc, macOS arm64, Windows x64
and arm64) and installs about 650 MB of `node_modules`; see
[js/README.md](https://github.com/brightertiger/repostal/blob/main/js/README.md).

## Results

Four-field accuracy (city, state, country and postcode all right), %, through this
package, beside libpostal. On clean, noisy3 and fresh, repostal-small and libpostal are
scored on the same first 20,000 rows of each set and repostal-large on the first 5,000, so
compare the large model's row with the others with care; real is all 30,000 strings for
every model. noisy3: typing noise training never saw;
fresh: generated addresses from held-out regions; real: 5,000 real places in six text
forms. Details and the rest of the numbers: the model cards and
[docs/results.md](https://github.com/brightertiger/repostal/blob/main/docs/results.md).

<!-- repostal_training.score_bundle on each released bundle (small: 20,000 rows per set,
large: 5,000; real: all 30,000); libpostal on the small model's rows. Sources in the model
cards. -->

| Model (rows of clean, noisy3, fresh) | clean | noisy3 | fresh | real (strict / lenient) | ms per address | download |
|---|---:|---:|---:|---:|---:|---:|
| repostal-small (default; 20,000) | 97.20 | 75.21 | 93.38 | 81.89 / 83.79 | 6.7 | 82 MB |
| repostal-large (5,000) | 97.94 | 79.86 | 94.34 | 84.19 / 85.77 | 78 | 524 MB |
| libpostal (Senzing model; 20,000) | 98.66 | 51.84 | 81.92 | 73.31 / 74.45 | 0.18 | |

Median time on one core. libpostal is far faster and better on clean text in its own
training format; repostal is ahead on noisy, generated and real addresses.

## Models

`Parser("small")` (default, 82 MB), `Parser("large")` (more accurate, slower), or
`Parser("/path/to/bundle")` for a local model directory. Options are keyword-only:
`Parser(model, revision=None, threads=None, cache_dir=None, local_files_only=False)`. With
`local_files_only=True` nothing is downloaded, and a model that is not fully cached raises
`huggingface_hub`'s `LocalEntryNotFoundError` (a `FileNotFoundError`). Each package version pins
the Hub revision of both models, so an installed version always runs the same weights.

## Known weak spots

- Japanese real addresses: repostal-small scores 24.9 strict / 59.9 lenient against
  libpostal's 57.5 / 68.8.
- Clean lines in Senzing's own format, which libpostal's Senzing model was trained on:
  97.4 against 99.4.
- Real addresses in South Africa, the Netherlands, the United Kingdom and Italy score low
  for every parser compared.

The model cards on the Hub have the full list and the numbers behind it.

## Licence

Code: MIT. Weights: CC-BY-4.0, with attribution to OpenStreetMap contributors,
OpenAddresses, GeoNames, libpostal and Senzing (the training data's sources; see the model
cards on the Hub).

## Training and documentation

Everything that makes the models (data preparation, training, export, pruning, bundling
and scoring) is in [training/](https://github.com/brightertiger/repostal/tree/main/training);
start with its README. [docs/](https://github.com/brightertiger/repostal/tree/main/docs)
has the full results, the project's history and the models' Hub cards.

## Citing

The evaluation of repostal and Thereabouts is a preprint, [Where Is This Place?](https://doi.org/10.5281/zenodo.25302722), by Ujjwal Singh Rao and Ricky Singh, archived on Zenodo under DOI [10.5281/zenodo.25302722](https://doi.org/10.5281/zenodo.25302722), which always resolves to the latest version. Cite it for the results; `CITATION.cff` has the software entry.

```bibtex
@misc{rao2026whereisthisplace,
  author       = {Rao, Ujjwal Singh and Singh, Ricky},
  title        = {Where Is This Place? Evaluating repostal and Thereabouts, Offline Libraries for Address Parsing and Place Lookup},
  year         = {2026},
  howpublished = {Preprint, Zenodo},
  doi          = {10.5281/zenodo.25302722},
  url          = {https://doi.org/10.5281/zenodo.25302722}
}
```
