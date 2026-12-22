"""What a prediction file was made from. Predictions are matched to a set's rows by position,
so each writer puts PREDS/<set>.meta.json beside PREDS/<set>.jsonl:

    {"set", "rows": predictions to be written, "limit": the --limit asked for or null,
     "set_sha256": of the set file, "set_version": its versions in build.json or null}

and each reader calls `verify`. Stdlib only (libpostal_preds runs in the `postal` venv)."""
import hashlib
import json
import os
import sys


def meta_path(pred_path):
    return os.path.splitext(pred_path)[0] + ".meta.json"


def _digest(path):
    """(sha256, number of lines) of a file."""
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for line in f:
            h.update(line)
            n += 1
    return h.hexdigest(), n


def _version(name, set_file):
    path = os.path.join(os.path.dirname(set_file), "build.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        entry = json.load(f).get(name, {})
    return {k: entry[k] for k in ("sets_version", "version") if k in entry} or None


def describe(name, set_file, rows, limit=None):
    """The sidecar of predictions for `rows` rows of a set. Call it when the set is read, not
    after predicting: the file may be rebuilt in between."""
    return {"set": name, "rows": rows, "limit": limit or None, "set_sha256": _digest(set_file)[0],
            "set_version": _version(name, set_file)}


def start(pred_path, meta):
    """Write the sidecar before the predictions, so that a run that dies leaves a file with
    fewer rows than its sidecar says."""
    os.makedirs(os.path.dirname(pred_path) or ".", exist_ok=True)
    if os.path.exists(pred_path):
        os.remove(pred_path)  # never an old file beside the new sidecar
    with open(meta_path(pred_path), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)


def verify(pred_path, name, set_file, n):
    """Exit with an error unless the `n` predictions read from `pred_path` were made on
    `set_file` as it is now and are all there. False when there is no sidecar to check."""
    path = meta_path(pred_path)
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    sha, total = _digest(set_file)
    if meta["set"] != name or meta["set_sha256"] != sha:
        raise SystemExit(f"{pred_path} was predicted on another {meta['set']} (version {meta['set_version']}) than "
                         f"{set_file} (version {_version(name, set_file)}): predict again")
    if n != meta["rows"] or (not meta["limit"] and n < total):
        raise SystemExit(f"{pred_path} has {n} predictions, but its run was to write {meta['rows']} "
                         f"(limit: {meta['limit']}) for the {total} rows of {set_file}: "
                         "it stopped early or was cut; predict again")
    return True


def warn_unverified(paths):
    """One warning for the prediction files that have no sidecar."""
    if paths:
        print("warning: no .meta.json beside " + ", ".join(paths) + ": cannot check that these predictions belong "
              "to the current sets or are complete; matching them to the first rows", file=sys.stderr, flush=True)
