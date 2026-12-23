# repostal

Address parser for Node.js that runs locally, with no API calls: it splits international
street addresses into labelled parts (house number, road, unit, postcode, city, state,
country, ...), in many languages and scripts, robust to typos and missing commas. The model
is downloaded once from the Hugging Face Hub and cached, then it works offline.

It installs with npm on Windows, Linux (glibc) and Apple silicon Macs, with nothing to
compile. A small transformer runs on CPU with ONNX Runtime. It is a libpostal alternative
that emits the same labels as libpostal's parser, without building a C library or
downloading libpostal's ~2 GB of data.

Use it when:

- you need an address parser for Node.js that works offline once the model is cached
- libpostal or `node-postal` will not build, on Windows or elsewhere
- you need to split international addresses into parts in JavaScript or TypeScript
- addresses must not be sent to an API

This is the JavaScript package of [repostal](https://github.com/brightertiger/repostal).
It runs the same models at the same pinned revisions as the Python package and gives the
same results.

## Install

```
npm install repostal
```

Node.js 22 or later, on Linux x64 and arm64 (glibc), macOS arm64, or Windows x64 and arm64:
the platforms where both native dependencies, `onnxruntime-node` and `tokenizers`, ship a
build. Elsewhere `Parser.load` rejects with an Error whose `code` is
`"UNSUPPORTED_PLATFORM"`. A fresh install takes about 650 MB of `node_modules`, almost all
of it `onnxruntime-node`; the models are downloaded separately.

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

`Parser.load(model, { revision, threads, cacheDir, localFilesOnly, token })`: `model` is
`"small"` (default), `"large"` (more accurate, slower), a local bundle directory or a Hub
repo id. `"small"` and `"large"` always mean the built-in models; use `"./small"` for a
directory of that name. `token` is a Hub access token for private or gated bundles (default:
the `HF_TOKEN` environment variable, when it starts with `hf_`).
Models are cached in the standard Hugging Face Hub folder, so Python and JavaScript share
one copy; a cached model needs no network. With `localFilesOnly: true` nothing is
downloaded, and a model that is not fully cached rejects with an Error whose `code` is
`"MODEL_NOT_CACHED"`.

`parseBatch` runs `threads` addresses at a time (default: the cores, at most 4) on worker
threads, because ONNX Runtime for Node runs a model on the calling thread. Each worker
loads its own copy of the model: about 310 MB of memory for repostal-small and 1.1 GB for
repostal-large (measured on Linux x64), on top of the parser itself. Each address runs alone,
so a result never depends on the rest of the list. `await parser.close()` waits for the
calls in progress, then stops the workers and frees the model.

## Command line

```
npx repostal parse "221B Baker Street, London"
npx repostal parse --model large < addresses.txt   # one address per line in, JSON lines out
npx repostal download [small|large]                # prints the cached model directory
```

## Results

Four-field accuracy (city, state, country and postcode all right), %, beside libpostal. On
clean, noisy3 and fresh, repostal-small and libpostal are scored on the same first 20,000
rows of each set and repostal-large on the first 5,000, so compare the large model's row with
the others with care; real is all 30,000 strings for every model. noisy3: typing noise
training never saw; fresh: generated addresses from held-out regions; real: 5,000 real places
in six text forms. Details:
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
