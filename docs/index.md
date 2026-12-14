# repostal

repostal is an address parser: text in, labelled address parts out (house number, road,
unit, postcode, city, state, country, ...), in many languages and scripts, robust to
typos and missing commas. A small transformer runs on CPU with ONNX Runtime; no torch.
The weights are downloaded from the Hugging Face Hub on first use and cached.

## Install

```
pip install repostal
```

## Quick start

```python
import repostal

parser = repostal.Parser()                     # repostal-small, downloaded once
r = parser.parse("221B Baker Street, London NW1 6XE, UK")
r.to_dict()      # {"house_number": "221B", "road": "Baker Street", "city": "London", ...}
r.get("city")    # "London", or None
```

See [Usage](usage.md) for batches, models and the command line.

## Links

- [PyPI](https://pypi.org/project/repostal/)
- [GitHub](https://github.com/brightertiger/repostal)
- [repostal-small](https://huggingface.co/brightertiger/repostal-small) on Hugging Face (default)
- [repostal-large](https://huggingface.co/brightertiger/repostal-large) on Hugging Face
- [Results](results.md) and [history](history.md)

Code is MIT. Weights are CC-BY-4.0, with attribution to OpenStreetMap contributors,
OpenAddresses, GeoNames, libpostal and Senzing.
