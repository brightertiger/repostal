---
description: repostal compared with libpostal as an address parser for Python. Installation, accuracy, speed and size from the project's own benchmarks, what libpostal does that repostal does not, and how to migrate parse_address calls.
---

# repostal vs libpostal

[libpostal](https://github.com/openvenues/libpostal) is the established open-source
library for parsing and normalising street addresses. repostal is a newer parser that
emits libpostal's label set. This page compares the two for people who are choosing
between them or looking for a libpostal alternative that installs with `pip`. The
benchmark numbers are the project's own and come from the [results page](results.md),
which describes the protocol and its caveats.

## Installation

repostal:

```
pip install repostal
```

The package downloads one model bundle from the Hugging Face Hub on first use (82 MB for
`repostal-small`, 524 MB for `repostal-large`) and caches it. It runs on CPU through ONNX
Runtime and does not need torch.

libpostal is a C library. According to its
[README](https://github.com/openvenues/libpostal#installation-maclinux), installing on
Mac or Linux means installing build prerequisites (`build-essential`, `autoconf`,
`automake`, `libtool`, `pkg-config` on Debian and Ubuntu), cloning the repository,
running `./bootstrap.sh`, `./configure --datadir=...`, `make` and `sudo make install`.
The README asks for a data directory "with a few GB of space", and says the data files are
downloaded from S3 when you run `make`. It lists an extra `--disable-sse2` option for
Apple silicon, and a separate MSYS2/MinGW procedure for Windows. The Python bindings are a
separate package, [pypostal](https://github.com/openvenues/pypostal), which states that
"you must install the libpostal C library" before `pip install postal`.

## Accuracy

Four-field accuracy is the share of addresses where city, state, country and postcode are
all right. Test sets: **clean** is held-out lines of libpostal's published training files,
so it favours libpostal's Senzing model; **noisy3** is the same addresses with typing
noise neither model trained on; **fresh** is generated addresses from held-out regions;
**real** is 5,000 real places from 20 countries in six text forms (strict / ward-lenient).

| model | clean | noisy3 | fresh | real (strict / lenient) |
|---|---:|---:|---:|---:|
| repostal-small | 97.20 | 75.21 | 93.38 | 81.89 / 83.79 |
| repostal-large | 97.94 | 79.86 | 94.34 | 84.19 / 85.77 |
| libpostal, Senzing model | 98.66 | 51.84 | 81.92 | 73.31 / 74.45 |
| libpostal, default model | 89.88 | 49.20 | 78.27 | 72.68 / 73.62 |

Rows are the first 20,000 of each set for repostal-small and 5,000 for repostal-large;
real is all 30,000. libpostal is scored on the same rows as repostal-small, so
repostal-large's libpostal figures differ slightly in the model card.

Reading the table: libpostal's Senzing model is the best on clean text, which is its own
training format. repostal is ahead on noisy, generated and real addresses. Where
libpostal is also better: Japanese real addresses (repostal-small 24.9 strict / 59.9
lenient against libpostal's 57.5 / 68.8). Real addresses in South Africa, the
Netherlands, the United Kingdom and Italy score low for every parser compared. The
[known weak spots](usage.md#known-weak-spots) list the rest.

## Speed and size

Measured on one core of a 4-core cloud VM, one address per call, as read from the
[results page](results.md). The VM was not verified quiet, so read the times as about
plus or minus 20 %.

| | median time per address | disk |
|---|---:|---:|
| libpostal, default model | 0.18 ms | 1,873 MB |
| libpostal, Senzing model | 0.18 ms | 2,983 MB |
| repostal-small | 6.7 ms | 82 MB |
| repostal-large | 78.2 ms | 524 MB |

libpostal is far faster per address, by roughly 37 times against repostal-small. The size
for libpostal is its address-parser model files on disk; after loading, its parser's
resident memory is about 1.86 GB (default) and 2.93 GB (Senzing). `parse_batch` in
repostal runs addresses in parallel across the available cores.

## What repostal does not do

repostal parses an address into labelled components, and nothing else. libpostal also
provides address normalisation: its `expand_address` function returns normalised
variants of an address for search indexing and hashing, applying language-specific rules
in what its README describes as 60+ languages. repostal has no equivalent. If you need
expansion or normalised forms for deduplication or matching, repostal does not replace
libpostal for that part.

## When to stay with libpostal

- You need `expand_address` or the normalisation it provides.
- Per-address latency matters more than accuracy on noisy input: libpostal takes 0.18 ms
  against 6.7 ms.
- Your inputs are clean, well-formed lines and you can run the Senzing model; on those it
  scores 98.66 against repostal-small's 97.20.
- Your data is mostly Japanese addresses, where libpostal scored higher in the project's
  benchmark.
- You already run libpostal in production with a build you control and it works.

## Migrating a parse call

libpostal's Python binding returns a list of `(value, label)` pairs. repostal returns a
result object, and the labels are the same set.

```python
# libpostal (pypostal)
from postal.parser import parse_address
parts = parse_address("221B Baker Street, London NW1 6XE, UK")
d = {label: value for value, label in parts}     # later duplicates overwrite earlier

# repostal
import repostal
parser = repostal.Parser()
r = parser.parse("221B Baker Street, London NW1 6XE, UK")
d = r.to_dict()          # first component of each label
r.get("postcode")        # 'NW1 6XE', or None
for c in r.components:   # label, value, start, end, score, in text order
    print(c.label, c.value, c.score)
```

Differences to expect: `to_dict()` keeps the first component of a repeated label,
whereas the dict comprehension above keeps the last, so use `r.components` if you need all
of them. Each repostal component also carries character offsets (`value` is always
`text[start:end]`) and a confidence score. `Parser.parse` has no `language` or `country`
arguments (the pypostal-style function [below](#switching-from-pypostal) accepts and ignores them). Create one `Parser` and reuse it; the same instance can be shared across threads. See [Usage](usage.md) for the rest of the
API.

## Switching from pypostal

For code that only calls `parse_address`, change one import:

```python
from postal.parser import parse_address             # before
from repostal.postal.parser import parse_address   # after
```

Same: the call `parse_address(address, language=None, country=None)`, the return value (a
list of `(value, label)` tuples in the order the parts appear, repeated labels kept) and
the label set.

Different:

- Values are the input's own text. libpostal lower-cases and normalises its output; this
  does not.
- `language` and `country` are accepted and ignored.
- There is no `expand_address`. repostal does not expand addresses.
- Python 3.9 or later.

Importing the module downloads nothing. The default model loads on the first call.
