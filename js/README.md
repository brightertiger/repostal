# repostal

Address parser for Node.js: text in, labelled address parts out (house number, road,
unit, postcode, city, state, country, ...), in many languages and scripts, robust to typos
and missing commas. A small transformer runs on CPU with ONNX Runtime. The weights are
downloaded from the Hugging Face Hub on first use and cached.

This is the JavaScript package of [repostal](https://github.com/brightertiger/repostal).
It runs the same models at the same pinned revisions as the Python package and gives the
same results.

## Install

```
npm install repostal
```

Node.js 20 or later.

## Example

```js
import { Parser } from "repostal";

const parser = await Parser.load();            // repostal-small, downloaded once
const r = await parser.parse("221B Baker Street, London NW1 6XE, UK");
r.toDict();      // { house_number: "221B", road: "Baker Street", city: "London", ... }
r.get("city");   // "London", or null
r.components;    // { label, value, start, end, score }, in text order
r.truncated;     // true if the text was longer than the model reads
parser.labels;   // label names, from the model

const results = await parser.parseBatch(texts); // same order as texts
```

`value` is the input text from `start` to `end`. `start` and `end` count Unicode code
points, as Python does, not UTF-16 code units: `Array.from(text).slice(start, end)`. A
component is a run of words with the same label, including the separators between them;
`score` is the lowest label probability among its words. `await parse(text)` is a shortcut
on a shared default parser.

`Parser.load(model, { revision, threads, cacheDir })`: `model` is `"small"` (default),
`"large"` (more accurate, slower) or a local bundle directory. `parseBatch` runs `threads`
addresses at a time (default: all cores) on worker threads, each with its own copy of the
model; each address runs alone, so a result never depends on the rest of the list. Models
are cached in the standard Hugging Face Hub folder, so Python and JavaScript share one
copy; a cached model needs no network.

## Command line

```
npx repostal parse "221B Baker Street, London"
npx repostal parse --model large < addresses.txt   # one address per line in, JSON lines out
npx repostal download [small|large]                # prints the cached model directory
```

## Results

Four-field accuracy (city, state, country and postcode all right), %, beside libpostal on
the same rows. noisy3: typing noise training never saw; fresh: generated addresses from
held-out regions; real: 5,000 real places in six text forms. Details:
[docs/results.md](https://github.com/brightertiger/repostal/blob/main/docs/results.md).

| Model | clean | noisy3 | fresh | real (strict / lenient) | ms per address | download |
|---|---:|---:|---:|---:|---:|---:|
| repostal-small (default) | 97.20 | 75.21 | 93.38 | 81.89 / 83.79 | 6.7 | 82 MB |
| repostal-large | 97.94 | 79.86 | 94.34 | 84.19 / 85.77 | 78 | 524 MB |
| libpostal (Senzing model) | 98.66 | 51.84 | 81.92 | 73.31 / 74.45 | 0.18 | |

Median time on one core, measured with the Python package.

More (known weak spots, the models, training): the
[main README](https://github.com/brightertiger/repostal#readme).

## Licence

Code: MIT. Weights (downloaded from the Hub, not part of this package): CC-BY-4.0, with
attribution to OpenStreetMap contributors, OpenAddresses, GeoNames, libpostal and Senzing
(the training data's sources; see the model cards on the Hub).
