"""Training data: a weighted mixture of line sources as an IterableDataset.

Each training line goes through the Rust binding's label-preserving noise
(`repostal_py.prepare_line`), then the model's own fast tokenizer with
`is_split_into_words=True`; the word label sits on a word's first piece, -100 elsewhere.
The tokenizer sees every piece of repostal's tokenizer (separators too), but only word
pieces carry labels, so predictions map one-to-one onto repostal's word tokens.
"""
import glob
import gzip
import json
import os
import random

import repostal_py
import torch
from torch.utils.data import IterableDataset, get_worker_info
from transformers import DataCollatorForTokenClassification

from .. import REPO
from ..constants import MAX_LENGTH, NOISE_WEIGHTS, TRAIN_MAX_LENGTH
from .shuffle_shards import LineReader


def pieces(text):
    """repostal's tokens of `text`: (strings, is_word flags, word byte spans)."""
    b = text.encode()
    toks = repostal_py.tokenize(text)
    return ([b[a:e].decode("utf-8", "replace") for a, e, _ in toks], [w for _, _, w in toks],
            [(a, e) for a, e, w in toks if w])


def encode(tok, text, labels=None, max_length=TRAIN_MAX_LENGTH):
    """Tokenize one text. Returns the encoding dict with `labels` (word label on first
    pieces, -100 elsewhere; word index instead of the label when `labels` is None)."""
    strs, isword, _ = pieces(text)
    return encode_pieces(tok, strs, isword, labels, max_length)


def encode_pieces(tok, strs, isword, labels=None, max_length=TRAIN_MAX_LENGTH):
    enc = tok(strs, is_split_into_words=True, truncation=True, max_length=max_length)
    word_of_piece, k = [], 0
    for w in isword:
        word_of_piece.append(k if w else None)
        k += w
    lab, prev = [], None
    for p in enc.word_ids():
        wi = word_of_piece[p] if p is not None and p != prev else None
        lab.append(-100 if wi is None else (labels[wi] if labels is not None else wi))
        prev = p
    out = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": lab}
    if "token_type_ids" in enc:
        out["token_type_ids"] = enc["token_type_ids"]
    return out


def open_text(path):
    """The lines of a text file, gzipped or not (see LineReader)."""
    return LineReader(gzip.open(path) if path.endswith(".gz") else open(path, "rb"))


class _Source:
    """One source's files for one worker. Many files: split across workers. Few files:
    every worker reads all of them and keeps every n-th line. Files are picked by size."""

    def __init__(self, cfg, wid, nw, rng, consumed):
        files = sorted(glob.glob(os.path.join(REPO, cfg["glob"])))
        self.name, self.weight = cfg["name"], float(cfg["weight"])
        self.heldout = cfg.get("heldout", False)
        self.rules = json.load(open(os.path.join(REPO, cfg["relabel"])))["rules"] if cfg.get("relabel") else None
        if len(files) >= nw:
            files, self.stride, self.offset = files[wid::nw], 1, 0
        else:
            self.stride, self.offset = nw, wid
        self.files = files
        self.sizes = [os.path.getsize(f) for f in files]
        total = sum(self.sizes) or 1
        # approximate resume: skip about the raw lines this worker already read from each
        # file (`consumed` counts this source's lines over all workers). Only lines that
        # became examples are counted: those dropped by the relabel rules, the held-out rule
        # or prepare_line are not, so a resume still re-reads about that share of them
        self.skip = [int(consumed / nw * self.stride * s / total) for s in self.sizes]
        self.handles = [None] * len(files)
        self.rng = rng

    def _line(self, i):
        while True:
            if self.handles[i] is None:
                self.handles[i] = open_text(self.files[i])
                for _ in range(self.skip[i] + self.offset):
                    if not self.handles[i].readline():
                        break
                self.skip[i] = 0
            line = self.handles[i].readline()
            for _ in range(self.stride - 1):
                self.handles[i].readline()
            if line:
                return line.rstrip("\n")
            self.handles[i].close()
            self.handles[i] = None  # cycle

    def next(self):
        while True:
            line = self._line(self.rng.choices(range(len(self.files)), self.sizes)[0])
            if self.rules is not None:
                line, _ = repostal_py.relabel_line(line, self.rules)
                if line is None:
                    continue
            if self.heldout and repostal_py.in_heldout_region(line):
                continue
            return line


class Mixture(IterableDataset):
    """Infinite stream of encoded examples from weighted sources.

    sources: [{name, glob, weight, heldout?, relabel?}] (globs relative to the repo).
    start_step and lines_per_step give the approximate resume: the seed moves with the step
    and each file skips its share of the lines already read.
    """

    def __init__(self, sources, tok, seed=0, max_length=TRAIN_MAX_LENGTH, noise_weights=NOISE_WEIGHTS,
                 start_step=0, lines_per_step=0, teacher_tok=None):
        self.sources, self.tok, self.teacher_tok = sources, tok, teacher_tok
        self.seed, self.max_length, self.noise = seed, max_length, tuple(noise_weights)
        self.start_step, self.lines_per_step = start_step, lines_per_step

    def __iter__(self):
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        seed = self.seed * 1_000_003 + self.start_step
        rng = random.Random(seed * 1009 + wid)
        consumed = self.start_step * self.lines_per_step
        # a source's share of the lines, as rng.choices draws them below: its weight over the
        # weights of the sources that have files
        total = sum(float(s["weight"]) for s in self.sources
                    if float(s["weight"]) > 0 and glob.glob(os.path.join(REPO, s["glob"]))) or 1
        srcs = [_Source(s, wid, nw, rng, consumed * float(s["weight"]) / total) for s in self.sources]
        if wid == 0:
            for s in srcs:
                if not s.files:
                    print(f"warning: source {s.name} has no files; its weight is dropped", flush=True)
        srcs = [s for s in srcs if s.files and s.weight > 0]
        if not srcs:
            raise RuntimeError("no training files found")
        weights = [s.weight for s in srcs]
        n = 0
        while True:
            line = rng.choices(srcs, weights)[0].next()
            r = repostal_py.prepare_line(line, seed, n * nw + wid, weights=self.noise)
            n += 1
            if isinstance(r, str):
                continue
            text, labels = r
            ex = encode(self.tok, text, None, self.max_length)
            words = ex["labels"]
            ex["labels"] = [-100 if w == -100 else labels[w] for w in words]
            if self.teacher_tok is not None:
                ex["words"] = words
                t = encode(self.teacher_tok, text, None, self.max_length)  # t_labels: word index
                ex.update({"t_" + k: v for k, v in t.items()})
            yield ex


class Collator:
    """DataCollatorForTokenClassification, once for the student and once for the teacher;
    with a teacher also `words`, the student's word index where `labels` has a label."""

    def __init__(self, tok, teacher_tok=None):
        self.s = DataCollatorForTokenClassification(tok, pad_to_multiple_of=8)
        self.t = DataCollatorForTokenClassification(teacher_tok, pad_to_multiple_of=8) if teacher_tok else None

    def __call__(self, feats):
        out = self.s([{k: v for k, v in f.items() if k != "words" and not k.startswith("t_")} for f in feats])
        if self.t is not None:
            words = out["labels"].clone()
            words[words != -100] = torch.tensor([w for f in feats for w in f["words"] if w != -100], dtype=torch.long)
            out["words"] = words
            t = self.t([{k[2:]: v for k, v in f.items() if k.startswith("t_")} for f in feats])
            out.update({"t_" + k: v for k, v in t.items()})
        return out


def eval_examples(rows, tok, max_length=MAX_LENGTH):
    """Encoded eval rows (gold labels on first pieces); rows whose repostal word count
    differs from the gold labels keep all -100 and so count as wrong in the scorer."""
    out = []
    for r in rows:
        _, _, spans = pieces(r["text"])
        ok = len(spans) == len(r["labels"])
        ex = encode(tok, r["text"], r["labels"] if ok else None, max_length)
        if not ok:
            ex["labels"] = [-100] * len(ex["labels"])
        out.append(ex)
    return out
