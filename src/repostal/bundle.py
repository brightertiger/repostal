"""Find and open a model bundle: a local directory, or a Hugging Face Hub repository that
huggingface_hub downloads once and caches.

A bundle (format 1) holds `model.onnx`, `tokenizer.json` and `repostal.json`; everything
model-specific is read from it, never from code: labels and word pattern from
`repostal.json`, the length limit from the truncation setting in `tokenizer.json`
(`max_length` in `repostal.json` is not read).
"""
from __future__ import annotations

import json
import os

FORMAT = 1
FILES = ["model.onnx", "tokenizer.json", "repostal.json"]
# Also fetched from the Hub, not read: config.json is the file the Hub counts downloads by.
HUB_FILES = FILES + ["config.json"]

# Model name -> (Hub repository, pinned commit), so an installed version always runs the
# same weights.
MODELS: dict[str, tuple[str, str]] = {
    "small": ("brightertiger/repostal-small", "093e05465baa3fb4f2946f292c93eaeb514a3324"),
    "large": ("brightertiger/repostal-large", "c3369ee0472d7f495b1efba51ec56cb45ce9fbf0"),
}
DEFAULT = "small"


def _is_path(model: str) -> bool:
    """True for anything that can only be meant as a directory, never a Hub repo id."""
    return (os.path.isabs(model) or model.startswith((".", "~")) or model.count("/") > 1
            or "\\" in model)


def resolve(model: str | None = None, *, revision: str | None = None,
            cache_dir: str | None = None, local_files_only: bool = False) -> str:
    """Local directory of `model`: a name in MODELS, a bundle directory or a Hub repo id,
    tried in that order (a directory called like a model is reached as `./small`).

    local_files_only: never download; a Hub model that is not fully cached raises
    huggingface_hub's LocalEntryNotFoundError (a FileNotFoundError)."""
    model = model or DEFAULT
    if model not in MODELS:
        path = os.path.abspath(os.path.expanduser(model))
        if os.path.isdir(path):
            return path
        if _is_path(model):
            raise FileNotFoundError(f"no bundle directory at {model}")
    repo, pinned = MODELS.get(model, (model, None))
    if "/" not in repo:
        raise ValueError(f"{model!r} is not a bundle directory or a known model "
                         f"({', '.join(MODELS)})")
    from huggingface_hub import snapshot_download  # only needed for Hub models
    from huggingface_hub.utils import LocalEntryNotFoundError

    kw = dict(revision=revision or pinned, cache_dir=cache_dir, allow_patterns=HUB_FILES)
    try:  # a complete cached snapshot needs no network
        path = snapshot_download(repo, local_files_only=True, **kw)
        if all(os.path.isfile(os.path.join(path, f)) for f in FILES):
            return path
    except OSError:  # not cached (LocalEntryNotFoundError)
        pass
    if local_files_only:
        raise LocalEntryNotFoundError(f"{repo} at revision {kw['revision'] or 'main'} is not "
                                      "fully cached and local_files_only is set")
    return snapshot_download(repo, **kw)  # downloads, or repairs a partial snapshot


def read_meta(path: str) -> dict:
    """The bundle's repostal.json, after checking its format number."""
    with open(os.path.join(path, "repostal.json"), encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: bundle format {meta.get('format')!r}, this repostal reads "
                         f"format {FORMAT}; upgrade repostal or use a matching bundle")
    return meta
