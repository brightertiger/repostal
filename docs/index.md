# repostal: multilingual address parser for Python and Node.js

repostal parses a free-form address string into labelled parts: house number, road, unit,
postcode, city, state, country and more. It handles many languages and scripts, and is
trained to cope with typos and missing commas. A small transformer runs on CPU with ONNX
Runtime, so there is no torch dependency and no GPU requirement. The model weights are
downloaded from the Hugging Face Hub on first use and cached.

## Install

```
pip install repostal
```

The Python package is on [PyPI](https://pypi.org/project/repostal/). The JavaScript package
is on [npm](https://www.npmjs.com/package/repostal): `npm install repostal`, Node.js 22 or
later (see [Usage](usage.md#javascript) and
[parse addresses in Node.js](parse-addresses-nodejs.md)).

## Quick start

```python
import repostal

parser = repostal.Parser()    # repostal-small, downloaded once
r = parser.parse("221B Baker Street, London NW1 6XE, UK")
r.to_dict()
# {'house_number': '221B', 'road': 'Baker Street', 'city': 'London',
#  'postcode': 'NW1 6XE', 'country': 'UK'}
r.get("city")                 # 'London', or None if the label is absent
```

Each component also carries its character span and a confidence score. See
[Usage](usage.md) for batches, model choice, threads and the command line.

## Labels

The label set is libpostal's: `house`, `category`, `near`, `house_number`, `road`, `unit`,
`level`, `staircase`, `entrance`, `po_box`, `postcode`, `suburb`, `city_district`, `city`,
`island`, `state_district`, `state`, `country_region`, `country` and `world_region`.
`parser.labels` returns the list from the loaded model.

## Languages and scripts

The models are multilingual transformers fine-tuned on address data from OpenStreetMap,
OpenAddresses, GeoNames and the libpostal/Senzing training files. The real-address test set
in the [results](results.md) covers 20 countries in six text forms. Accuracy varies by
country, and the [known weak spots](usage.md#known-weak-spots) are listed, including
Japanese real addresses, where libpostal scores higher.

## Two models

| model | download | median time per address (one core) | real addresses, strict / lenient |
|---|---:|---:|---:|
| `repostal-small` (default) | 82 MB | 6.7 ms | 81.89 / 83.79 |
| `repostal-large` | 524 MB | 78 ms | 84.19 / 85.77 |

Select with `Parser("small")` or `Parser("large")`. Figures are four-field accuracy on the
project's own test sets; the [results page](results.md) states the protocol and the
caveats.

## repostal or libpostal?

libpostal is much faster per address (0.18 ms median in the same benchmark), and slightly
better on clean text in its own training format. repostal is ahead on noisy, generated and
real addresses, installs with `pip`, and its bundle is 82 MB instead of about 1.9 GB. The
page [repostal vs libpostal](libpostal-alternative.md) compares installation, accuracy and
footprint, lists what libpostal does that repostal does not, and shows how to migrate a
`parse_address` call.

## Links

- [GitHub](https://github.com/brightertiger/repostal)
- [PyPI](https://pypi.org/project/repostal/)
- [repostal-small](https://huggingface.co/brightertiger/repostal-small) on Hugging Face (default)
- [repostal-large](https://huggingface.co/brightertiger/repostal-large) on Hugging Face
- [Results](results.md) and [history](history.md)
- [Preprint: Where Is This Place?](https://doi.org/10.5281/zenodo.25302722), with Ricky Singh, on Zenodo

Code is MIT. Weights are CC-BY-4.0, with attribution to OpenStreetMap contributors,
OpenAddresses, GeoNames, libpostal and Senzing.
