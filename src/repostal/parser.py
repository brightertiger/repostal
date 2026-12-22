"""The parser: a bundle's tokenizer and ONNX model on CPU, word labels to components."""
from __future__ import annotations

import os
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .bundle import read_meta, resolve
from .encode import Encoded, Encoder
from .results import Component, Parsed


def _cores() -> int:
    """Cores this process may run on."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


_parsers: weakref.WeakSet[Parser] = weakref.WeakSet()


def _after_fork() -> None:
    """A forked child has the parsers' pools but not their threads, and maybe a held lock."""
    for parser in _parsers:
        parser._pool = None
        parser._lock = threading.Lock()


if hasattr(os, "register_at_fork"):  # not on Windows
    os.register_at_fork(after_in_child=_after_fork)


class Parser:
    """Labels the parts of address texts. One Parser is safe to share across threads.

    model: a bundle directory, a model name, or a Hugging Face Hub repo id (None: the
    default model). threads: how many addresses `parse_batch` runs at once (None: all
    cores available to the process). local_files_only: never download; a Hub model that is
    not fully cached raises huggingface_hub's LocalEntryNotFoundError.

    Every address runs through the model alone, unpadded, so its result never depends on
    what else is in the list (int8 models quantise activations with one scale per run).

    `close()`, or leaving a `with` block, stops the threads.
    """

    def __init__(self, model: str | None = None, *, revision: str | None = None,
                 threads: int | None = None, cache_dir: str | None = None,
                 local_files_only: bool = False):
        if threads is not None and (not isinstance(threads, int) or threads < 1):
            raise ValueError(f"threads must be a positive integer or None, got {threads!r}")
        path = resolve(model, revision=revision, cache_dir=cache_dir,
                       local_files_only=local_files_only)
        meta = read_meta(path)
        self.labels: tuple[str, ...] = tuple(meta["labels"])
        self.model = f"{meta['name']} {meta['version']}"
        self._encoder = Encoder(path, meta)
        import onnxruntime as ort  # here, not at the top: `import repostal` stays light

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        onnx = os.path.join(path, "model.onnx")
        try:
            self._session = ort.InferenceSession(onnx, options,
                                                 providers=["CPUExecutionProvider"])
        except Exception as e:  # onnxruntime's exceptions share no narrower base
            raise ValueError(f"cannot load {onnx}: {e}") from e
        self._inputs = [i.name for i in self._session.get_inputs()]
        self._threads = threads or _cores()
        self._pool: ThreadPoolExecutor | None = None  # made by the first parse_batch
        self._lock = threading.Lock()
        self._closed = False
        _parsers.add(self)

    def __enter__(self) -> Parser:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Wait for the batches in progress, then stop the threads. Calls made after
        `close` fail; closing again does nothing."""
        with self._lock:
            self._closed = True
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("this repostal Parser is closed")

    def parse(self, text: str) -> Parsed:
        """Parse one address."""
        self._check_open()
        return self._row(text, self._encoder.encode_batch([_checked(text)])[0])

    def parse_batch(self, texts: list[str]) -> list[Parsed]:
        """Parse many addresses on the parser's threads; results are in input order and
        equal to `parse` of each text."""
        self._check_open()
        if isinstance(texts, (str, bytes)):
            raise TypeError(f"expected a list of str, got {type(texts).__name__}")
        texts = [_checked(t) for t in texts]
        encs = self._encoder.encode_batch(texts)
        with self._lock:  # held while submitting, so close() cannot stop the pool in between
            self._check_open()
            if self._pool is None:
                self._pool = ThreadPoolExecutor(self._threads, thread_name_prefix="repostal")
            rows = self._pool.map(self._row, texts, encs)
        return list(rows)

    def _row(self, text: str, enc: Encoded) -> Parsed:
        if not enc.spans:
            return Parsed(text, (), enc.truncated)
        ids = np.array([enc.ids], np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids),
                "token_type_ids": np.zeros_like(ids)}
        logits = self._session.run(["logits"], {n: feed[n] for n in self._inputs})[0][0]
        z = np.exp(logits - logits.max(-1, keepdims=True))
        return _parsed(text, enc, z / z.sum(-1, keepdims=True), self.labels)


def _checked(text) -> str:
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    return text


def _parsed(text: str, enc: Encoded, probs: np.ndarray, labels: tuple[str, ...]) -> Parsed:
    """Join adjacent words with the same label into components. A component runs from its
    first word's start to its last word's end, so separators between its words stay in it."""
    p = probs[enc.first]
    best = p.argmax(-1)
    runs: list[list] = []  # [label id, start, end, score]
    for (start, end), lab, score in zip(enc.spans, best, p[np.arange(len(best)), best]):
        if runs and runs[-1][0] == lab:
            runs[-1][2] = end
            runs[-1][3] = min(runs[-1][3], score)
        else:
            runs.append([lab, start, end, score])
    comps = tuple(Component(labels[lab], text[s:e], s, e, float(sc)) for lab, s, e, sc in runs)
    return Parsed(text, comps, enc.truncated)
