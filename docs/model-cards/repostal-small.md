---
license: cc-by-4.0
base_model: microsoft/Multilingual-MiniLM-L12-H384
pipeline_tag: token-classification
library_name: onnx
language: multilingual
tags:
- address-parsing
- token-classification
- multilingual
- onnx
- int8
---

# repostal-small

The default model of [repostal](https://github.com/brightertiger/repostal), an address
parser: text in, labelled address parts out (house number, road, postcode, city, state,
country, ...). A 6-layer multilingual MiniLM token classifier, distilled from
[repostal-large](https://huggingface.co/brightertiger/repostal-large), vocabulary pruned
to the pieces its training text uses, int8, run on CPU by ONNX Runtime.

```python
# pip install repostal
import repostal
repostal.Parser().parse("221B Baker Street, London NW1 6XE, UK").to_dict()
```

`Parser()` downloads this repository once (`model.onnx`, `tokenizer.json`,
`repostal.json`) and caches it. The files are a repostal bundle (format 1); they are not
a `transformers` checkpoint.

## Tutorials

Step-by-step guides. Each has a notebook that opens in Colab.

- [Split an address column into street, city, postcode and country in pandas](https://brightertiger.github.io/repostal/split-address-column-pandas/) ([notebook](https://colab.research.google.com/github/brightertiger/repostal/blob/main/examples/notebooks/split-address-column-pandas.ipynb))
- [Parse international addresses in Python without building libpostal](https://brightertiger.github.io/repostal/parse-international-addresses-python/) ([notebook](https://colab.research.google.com/github/brightertiger/repostal/blob/main/examples/notebooks/parse-international-addresses-python.ipynb))
- [Parse international addresses in Node.js without building libpostal](https://brightertiger.github.io/repostal/parse-addresses-nodejs/) ([script](https://github.com/brightertiger/repostal/blob/main/examples/node/parse-addresses.mjs))
- [Split an address column in a CSV file with Node.js](https://brightertiger.github.io/repostal/split-address-csv-nodejs/) ([script](https://github.com/brightertiger/repostal/blob/main/examples/node/split-address-csv.mjs))
- [Match or deduplicate customer records by address](https://brightertiger.github.io/repostal/match-deduplicate-records-by-address/) ([notebook](https://colab.research.google.com/github/brightertiger/repostal/blob/main/examples/notebooks/match-deduplicate-records-by-address.ipynb))

## Results

This bundle through the package (`repostal.Parser().parse`, one address per call), beside
libpostal on the same rows. Four-field accuracy: city, state, country and postcode all
right, in %.

<!-- repostal-small: repostal_training.score_bundle on this bundle, score/int8_long/scores.json of run
std_minilm6_distil (first 20,000 rows of clean, noisy3 and fresh; real: all 30,000).
libpostal: its saved predictions data/base/{senzing,default}/preds cut to the same rows and
rescored with repostal_training.eval.score. -->

| Model | clean | noisy3 | fresh | real (strict / lenient) |
|---|---:|---:|---:|---:|
| **repostal-small** | 97.20 | **75.21** | **93.38** | **81.89 / 83.79** |
| libpostal, Senzing model | **98.66** | 51.84 | 81.92 | 73.31 / 74.45 |
| libpostal, default model | 89.88 | 49.20 | 78.27 | 72.68 / 73.62 |

Full parse (every word labelled right), same rows: repostal-small 96.28 clean, 71.41
noisy3, 88.41 fresh; libpostal (Senzing model) 97.82, 40.69, 71.53.

- **clean**: held-out lines of libpostal's published training files (Senzing 2025 and
  2017), rendered as typed text. libpostal's Senzing model was trained on most of these
  sources, so clean favours it.
- **noisy3**: the same addresses with one to three kinds of noise that training never
  used: OCR-style character confusions, transliteration, truncation, swapped and joined
  words.
- **fresh**: generated addresses from regions held out of training.
- **real**: 5,000 real places (Overture, 20 countries) in six text forms; strict needs
  city, state, postcode and country as given, lenient also accepts a city given as a ward
  of a larger city (Japanese and Korean wards, Mexico City, Jakarta).

## Time and size

<!-- speed: score/int8_long/speed.json (90,000 addresses); libpostal: data/base/senzing.bench.json -->

| | median | p99 | download |
|---|---:|---:|---:|
| repostal-small, one thread | 6.7 ms | 16.1 ms | 82 MB |
| libpostal (Senzing model) | 0.18 ms | 0.43 ms | |

Measured on one core of a 4-core cloud VM. `parse_batch` runs addresses in parallel on
all available cores.

## Labels

`house`, `category`, `near`, `house_number`, `road`, `unit`, `level`, `staircase`,
`entrance`, `po_box`, `postcode`, `suburb`, `city_district`, `city`, `island`,
`state_district`, `state`, `country_region`, `country`, `world_region` (libpostal's label
set).

## Known weak spots

<!-- score/int8_long/scores.json: real.per_cc, clean.per_source; libpostal as above -->

- **Japanese real addresses**: 24.9 strict / 59.9 lenient, against libpostal's 57.5 /
  68.8 (1,500 addresses).
- **Clean lines in Senzing's own format**: 97.4 against libpostal's 99.4 (18,360 rows of
  clean); libpostal's Senzing model was trained on these files.
- Other countries with low real-address scores for every parser compared: South Africa
  (36.2), the Netherlands (46.3), the United Kingdom (66.5), Italy (67.0).
- The checkpoint was chosen by token accuracy on the first 2,000 rows of the clean test
  set, which stay in the clean score.

## Training data and attribution

Fine-tuned on libpostal's published training files, Senzing v1.2.0 (2025, 60 % of the
mix by weight) and the 2017 release (15 %), and on generated addresses from Overture and
GeoNames data (10 %), with label-preserving typing noise. Held-out addresses are never
trained on. Sources: OpenStreetMap (ODbL), OpenAddresses (various, mostly CC-BY),
GeoPlanet and GeoNames (CC-BY); Senzing's training files are linked from an Apache-2.0
repository, with no licence stated on the files themselves.

Attribution: © OpenStreetMap contributors; OpenAddresses; GeoNames; libpostal; Senzing.

## Licence

Weights: CC-BY-4.0, with the attribution above. Base model
(`microsoft/Multilingual-MiniLM-L12-H384`, first 6 layers): MIT. The `repostal` package and
training code: MIT. Whether weights trained on ODbL data carry further obligations is not
settled law.
