# Changelog

All notable changes to the `repostal` package. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## Unreleased

### Added

- `repostal.postal.parser.parse_address(address, language=None, country=None)`, so code
  written for pypostal switches to repostal by changing one import. It returns the same
  `(value, label)` pairs in input order. Values are not lower-cased or normalised the way
  libpostal does, `language` and `country` are ignored, and there is no `expand_address`.

## [0.2.3] - 2026-12-16

### Fixed

- `pip install repostal` gave a `Parser()` that failed with
  `'Tokenizer' object has no attribute 'no_padding'`, because `tokenizers` 1.0.0 reworked its
  Python API (no `is_pretokenized`, word ids, offsets or standalone pre-tokenizers). The Python
  package now requires `tokenizers>=0.21.2,<1`. The npm package is unaffected: it uses
  `tokenizers ^0.23.2`, which already excludes 1.x.

## [0.2.2] - 2026-12-15

### Changed

- Package metadata only: clearer summary and keywords on PyPI and npm. No code changes.

## [0.2.1] - 2026-12-15

### Changed

- Both packages now also fetch `config.json` from the model repository, the file the
  Hugging Face Hub counts model downloads by. Nothing reads it.
- The pinned model revisions moved to the commits that add that file. The weights are
  unchanged, so results are unchanged.
- The package links point to the documentation site.

## [0.2.0] - 2026-12-04

### Added

- The JavaScript package `repostal` on npm (folder `js/`, Node.js 22 or later, on Linux
  x64 and arm64 with glibc, macOS arm64, Windows x64 and arm64): `Parser.load`, the
  top-level `parse(text)`, `parser.parse`, `parser.parseBatch`, `parser.close` and the
  `repostal` command, on the same models at the same pinned revisions. Components, spans (in code points) and labels
  are identical to the Python package's; scores agree to 1e-4. Models are cached in the
  standard Hugging Face Hub folder that Python uses. `parseBatch` runs on worker threads
  (default: the cores, at most 4), each holding its own copy of the model.
- `local_files_only` (Python, `Parser(..., local_files_only=True)`) and `localFilesOnly`
  (JavaScript, `Parser.load(model, {localFilesOnly: true})`): never download; a model that
  is not fully cached raises `huggingface_hub`'s `LocalEntryNotFoundError` in Python and
  rejects with an Error whose `code` is `"MODEL_NOT_CACHED"` in JavaScript.
- CI tests the JavaScript package on Node.js 22 and 24; the publish workflow can publish it
  to npm with provenance.

No change to parsing: the same models at the same pinned revisions give the same results
as 0.1.1.

## [0.1.1] - 2026-12-04

### Changed

- The repository has a standard package layout: the package at the root (`src/`,
  `tests/`, `pyproject.toml`), the training pipeline under `training/`.
- One README for the package and its PyPI page; training instructions moved to
  `training/README.md`.

### Added

- `py.typed`: the package ships its type hints.
- Classifiers for Python 3.9 to 3.13, a `dev` extra (pytest, ruff) and a Changelog link.

No change to parsing: the same models at the same pinned revisions give the same results
as 0.1.0.

## [0.1.0] - 2026-12-04

### Added

- First release: `repostal.Parser` with `parse` and `parse_batch`, the `repostal`
  command line (`parse`, `download`), and two models on the Hugging Face Hub,
  `repostal-small` (default) and `repostal-large`, at pinned revisions.

[0.2.3]: https://github.com/brightertiger/repostal/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/brightertiger/repostal/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/brightertiger/repostal/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/brightertiger/repostal/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/brightertiger/repostal/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/brightertiger/repostal/releases/tag/v0.1.0
