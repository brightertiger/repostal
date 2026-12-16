# Usage

## Parsing one address

```python
import repostal

parser = repostal.Parser()
r = parser.parse("221B Baker Street, London NW1 6XE, UK")
r.to_dict()      # label to value, first component of each label
r.get("city")    # value of the first component with that label, or None
r.components     # Component(label, value, start, end, score), in text order
r.truncated      # True if the text was longer than the model reads
parser.labels    # label names, from the model
```

`value` is always `text[start:end]`. A component is a run of words with the same label,
including the separators between them. `score` is the lowest label probability among its
words. `repostal.parse(text)` is a shortcut on a shared default parser.

## Batches and threads

```python
results = parser.parse_batch(texts)            # same order as texts
```

`parse_batch` runs the addresses in parallel on `threads` threads (None: all cores
available to the process). Each address runs alone, so a result never depends on the rest
of the list, and `parse_batch(texts)` equals `[parse(t) for t in texts]`. One `Parser` can
be shared across threads.

## Models

`Parser("small")` is the default (82 MB). `Parser("large")` is more accurate and slower.
`Parser("/path/to/bundle")` loads a local model directory. Options are keyword-only:

```python
Parser(model, revision=None, threads=None, cache_dir=None, local_files_only=False)
```

With `local_files_only=True` nothing is downloaded, and a model that is not fully cached
raises `huggingface_hub`'s `LocalEntryNotFoundError` (a `FileNotFoundError`). Each package
version pins the Hub revision of both models, so an installed version always runs the same
weights.

## Coming from pypostal

`from repostal.postal.parser import parse_address` gives pypostal's call and return shape
(a list of `(value, label)` pairs). Values are not normalised and `language` and `country`
are ignored. See [repostal vs libpostal](libpostal-alternative.md#switching-from-pypostal).

## Command line

```
repostal parse "221B Baker Street, London"
repostal parse --model large < addresses.txt   # one address per line in, JSON lines out
repostal download [small|large]                # prints the cached model directory
```

## JavaScript

The JavaScript package is on [npm](https://www.npmjs.com/package/repostal) and needs Node.js 22 or later. Its source is in the [`js/` directory](https://github.com/brightertiger/repostal/tree/main/js) of the repository.

```
npm install repostal
```

```js
import { Parser } from "repostal";

const parser = await Parser.load();            // or Parser.load("large"), or a bundle directory
const r = await parser.parse("221B Baker Street, London NW1 6XE, UK");
r.toDict();
await parser.parseBatch(texts);
```

The npm package needs Node.js 22 or later and gives the same components as the Python
package. Source and platform notes:
[js/README.md](https://github.com/brightertiger/repostal/blob/main/js/README.md).

## Known weak spots

- Japanese real addresses: repostal-small scores 24.9 strict / 59.9 lenient against
  libpostal's 57.5 / 68.8.
- Clean lines in Senzing's own format, which libpostal's Senzing model was trained on:
  97.4 against 99.4.
- Real addresses in South Africa, the Netherlands, the United Kingdom and Italy score low
  for every parser compared.

The [results](results.md) and the model cards have the numbers.
