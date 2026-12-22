# Changelog

All notable changes to the `repostal` package. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Python: `Parser.close()` and `with Parser() as p:`. Calls made after `close` raise
  `RuntimeError`.
- JavaScript: the `token` option of `Parser.load`; it, or else `HF_TOKEN`, is now used for
  private or gated bundles. An `HF_TOKEN` that does not start with `hf_` is ignored.

### Changed

- `small` and `large` always mean the built-in models, even when the working directory has a
  directory of that name; use `./small` for a local one. Local bundle paths are resolved to
  absolute paths.
- Python: `threads` must be a positive integer or `None` (`0` used to mean all cores; `-1`
  failed later, in `parse_batch`).
- `parse_batch` / `parseBatch` given a bare string raise `TypeError` instead of parsing it
  character by character. In the TypeScript typings the batch type excludes `string`, and the
  `Parser`, `Parsed` and `Component` constructors are private.
- JavaScript: `parseBatch`'s worker threads now all stop after the idle timeout; the next
  batch pays the model reload time.
- Both command lines write each line's result as soon as the line arrives instead of waiting
  for 1,024 lines or the end of input, read and write UTF-8 (invalid bytes become U+FFFD),
  and exit quietly with status 0 when the reader closes the pipe
  (`repostal parse < file | head -1`).

### Fixed

- Python: `parse_batch` hung forever in a forked child process when the parent had already
  called it.
- JavaScript: a Hub repository loaded by branch or tag could resolve to a directory without
  `model.onnx` and was downloaded again on every load. It now resolves to one commit and works
  offline once cached.
- JavaScript: two concurrent first loads of the same model, in one process or in several,
  could fail with `ENOENT ... rename`. A lock file under `.locks/` in the cache now lets one
  process download at a time.
- JavaScript: `parseBatch` with a relative bundle path failed after `process.chdir`.
- Python: a string with a lone surrogate raised `UnicodeEncodeError`. A `model.onnx` that
  cannot be loaded now raises `ValueError` naming the file, and the command line prints one
  line instead of a traceback.

### Training and evaluation

Benchmark figures in the README and docs predate these changes and are to be regenerated.

- Held-out split: the case folding of the Rust training filter now equals Python's
  `str.casefold()` (Unicode 15.0) for every code point. Before, some held-out addresses with
  Greek, Cherokee, Cyrillic, Latin or Armenian letters could still be trained on.
- noisy3: the `translit` noise op no longer decomposes Hangul or strips marks from kana, Thai
  and Indic scripts. The set is now `NOISY3_VERSION = 2` and must be rebuilt.
- Evaluation sets: every rendered set records `sets_version` (now 2) in `build.json`, and the
  `fresh` set is ordered by a per-line hash, so adding a row no longer reorders the rest.
  Rebuilt sets differ from the 2026-12-03 ones.
- libpostal baseline: its output is aligned to the input after Unicode composition, so correct
  parses of decomposed text are no longer counted as wrong.
- Four-field accuracy on the labelled sets compares word positions rather than field text (the
  real-address set still compares normalised text).
- Training: Japanese lines with adjacent kana fields are no longer dropped, distillation
  matches student and teacher words per row, the final step is validated and can become
  `hf_best`, `--set` rejects unknown keys and coerces types, and resume divides the lines to
  skip between sources by their share of the weights (still approximate).
- Tools: `fetch_files.sh` and `run_pool.sh` fail instead of reporting success after a failed
  download or dropped stream; `repostal-shard` refuses to resume with different parameters and
  is reproducible for a fixed seed; `prune` no longer reuses a token-count cache from a
  different run; `predict --onnx` writes beside the ONNX file instead of over the PyTorch
  predictions; `export` measures agreement with PyTorch one row at a time, as shipped.
- Held-out split: the Rust rule now also equals Python's on malformed lines (a token without
  `/`), and training reads a line with a lone carriage return as one line, as the split does.
- Predictions: every prediction file gets a `<set>.meta.json` beside it (rows, limit, hash and
  version of the set). Scoring fails when the set has changed or rows are missing; files made
  before this change score with a warning.
- Configs: the six training configs share `configs/base.yaml`, and the distilled ones name
  their starting run in `init_from`, which must exist on disk. `--set` may be repeated.
- `sample_pool.py` defaults to `BOTTOM_K` 1000, as the Rust tool and `run_pool.sh` do.
- Structure: the Rust `train.rs` is split into modules with one line parser; the Python data
  scripts share `data/lines.py` and no longer run on import; shared constants live in
  `repostal_training/constants.py`, and Rust tests fail if they drift from the Python ones.
- Tests: the Python and JavaScript suites assert one shared fixture of expected components,
  and CI also runs on macOS and Windows and with the lowest supported Python dependencies.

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

[Unreleased]: https://github.com/brightertiger/repostal/compare/v0.2.3...HEAD
[0.2.3]: https://github.com/brightertiger/repostal/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/brightertiger/repostal/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/brightertiger/repostal/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/brightertiger/repostal/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/brightertiger/repostal/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/brightertiger/repostal/releases/tag/v0.1.0
