# Changelog

All notable changes to the `repostal` package. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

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

[0.1.1]: https://github.com/brightertiger/repostal/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/brightertiger/repostal/releases/tag/v0.1.0
