"""Vocabulary pruning for the shipped export: keep the pieces that training text produces,
plus a margin, slice the embedding rows to them and write the model next to a tokenizer.json
with the ids remapped (ids keep their order, so the special tokens keep theirs).

  python -m repostal_training.prune HF_DIR OUT_DIR [--lines N] [--top N] [--check-limit N]

Kept: every piece of data/splits/train.tsv and the generated shards with places lines (or of
the first N lines of each), encoded the way training encodes (repostal_py.prepare_line
noise with the noise_weights of the run's HF_DIR/../config.yaml, repostal's words, the model's
tokenizer with is_split_into_words), plus every added or special token, every
single-character piece (with or without the word-start marker), the byte-fallback pieces
and, with --top N, the N most likely pieces (Unigram: by score; BPE: the lowest ids). The
counted pieces are cached in OUT_DIR/seen.npy, so another --top reuses them; seen.json holds
what they were counted from (lines, tokenizer, source files), and a difference counts again.
- Unigram: dropping pieces never changes the best segmentation of a text whose pieces are
  all kept, so such text encodes exactly as before.
- BPE: the two parts of every merge whose result is kept are kept too (to a fixed point),
  and the merges among kept tokens, so the merge sequence of such text is unchanged.

The check runs every test set through both tokenizers. A row whose (remapped) ids are equal
gets bit-identical logits, so only the rows whose encoding changed run through both models
(PyTorch, CPU). OUT_DIR/prune.json gets, per set and per script: rows, encodings equal,
predictions equal; with HF_DIR/eval/preds present (repostal_training.eval.predict) also the scores of those
predictions and of the same with the pruned model's predictions on the changed rows; and
`agree`, the same counts over every set, per script. Exit status 1 when predictions are
equal on less than 99.9 % of all rows.
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import shutil

import numpy as np
import repostal_py
import torch
import yaml
from tokenizers import Tokenizer
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .eval import HELDOUT, load_set, set_path
from .eval.real import score_real
from .eval.score import read_preds, score, script_of, write_preds
from .eval.sidecar import describe, verify, warn_unverified

from . import REPO
from .constants import MAX_LENGTH, NOISE_WEIGHTS
from .data.loader import open_text, pieces
from .eval.predict import Predictor, merge_spans

# training read gen_f/noplaces_shuf; all_shuf is the same generated text with the places
# lines, so the place names of every script are part of the margin
TRAIN = ("data/splits/train.tsv", "data/gen_f/all_shuf/shard-*.tsv.gz")
BATCH = 4096
MIN_AGREE = 0.999


def train_lines(n):
    """The first n lines of each training source (n 0: every line)."""
    for pattern in TRAIN:
        k = 0
        for path in sorted(glob.glob(os.path.join(REPO, pattern))):
            with open_text(path) as f:
                for line in f:
                    yield line.rstrip("\n")
                    k += 1
                    if n and k >= n:
                        break
            if n and k >= n:
                break


def encode_ids(tok, texts, max_length=MAX_LENGTH):
    """Piece ids of texts, as the package encodes them (and training, which cuts them shorter)."""
    return tok([pieces(t)[0] for t in texts], is_split_into_words=True, truncation=True,
               max_length=max_length)["input_ids"]


def run_noise(hf_dir):
    """The noise_weights the run trained with; the default without a saved run config."""
    path = os.path.join(hf_dir, "..", "config.yaml")
    if not os.path.exists(path):
        return NOISE_WEIGHTS
    with open(path) as f:
        return tuple(yaml.safe_load(f).get("noise_weights", NOISE_WEIGHTS))


def seen_pieces(tok, size, lines, noise):
    seen, buf = np.zeros(size, bool), []
    for i, line in enumerate(train_lines(lines)):
        r = repostal_py.prepare_line(line, 0, i, weights=noise)
        if not isinstance(r, str):
            buf.append(r[0])
        if len(buf) == BATCH:
            for ids in encode_ids(tok, buf):
                seen[ids] = True
            buf = []
        if i % 1_000_000 == 0:
            print(f"{i} lines, {seen.sum()} pieces", flush=True)
    for ids in encode_ids(tok, buf):
        seen[ids] = True
    return seen


def cached_pieces(tok, hf_dir, out, size, lines):
    """seen_pieces, reused from OUT_DIR when it was counted from the same inputs."""
    noise = run_noise(hf_dir)
    files = [p for pattern in TRAIN for p in sorted(glob.glob(os.path.join(REPO, pattern)))]
    with open(os.path.join(hf_dir, "tokenizer.json"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    key = {"lines_per_source": lines, "tokenizer_sha256": sha, "vocab": size, "noise": list(noise),
           "sources": [[os.path.relpath(p, REPO), os.path.getsize(p)] for p in files]}
    cache, meta = os.path.join(out, "seen.npy"), os.path.join(out, "seen.json")
    if os.path.exists(cache):
        if os.path.exists(meta) and json.load(open(meta)) == key:
            return np.load(cache)
        if not files:
            raise SystemExit(f"{cache} was counted from other inputs, and there is no training text to count again")
        print(f"{cache} was counted from other (or unrecorded) inputs: counting again", flush=True)
    seen = seen_pieces(tok, size, lines, noise)
    np.save(cache, seen)
    json.dump(key, open(meta, "w"), indent=1)
    return seen


def prune_tokenizer(t, seen, top=0):
    """Remap tokenizer.json `t` in place to the kept pieces; -> kept old ids (sorted)."""
    m = t["model"]
    if m["type"] == "Unigram":
        vocab = [p for p, _ in m["vocab"]]
        likely = np.argsort([-s for _, s in m["vocab"]], kind="stable")
    elif m["type"] == "BPE":
        vocab = sorted(m["vocab"], key=m["vocab"].get)
        assert [m["vocab"][p] for p in vocab] == list(range(len(vocab))), "BPE ids are not dense"
        likely = np.arange(len(vocab))  # roughly the merge order
    else:
        raise SystemExit(f"cannot prune a {m['type']} tokenizer")
    # added tokens can have ids past the model's vocabulary
    keep = np.zeros(max([len(vocab)] + [a["id"] + 1 for a in t["added_tokens"]]), bool)
    known = seen[:len(vocab)]
    keep[:len(known)] = known
    keep[likely[:top]] = True
    for a in t["added_tokens"]:
        keep[a["id"]] = True
    for i, p in enumerate(vocab):
        if len(p.lstrip("▁")) <= 1 or (p.startswith("<0x") and len(p) == 6):
            keep[i] = True
    if m["type"] == "BPE":
        merges = [tuple(x) if isinstance(x, list) else tuple(x.split(" ")) for x in m["merges"]]
        idx = m["vocab"]
        grew = True
        while grew:
            grew = False
            for a, b in reversed(merges):
                if keep[idx[a + b]] and not (keep[idx[a]] and keep[idx[b]]):
                    keep[idx[a]] = keep[idx[b]] = grew = True
        m["merges"] = [x for x, (a, b) in zip(m["merges"], merges)
                       if keep[idx[a]] and keep[idx[b]] and keep[idx[a + b]]]
    old = np.flatnonzero(keep)
    new = {int(o): n for n, o in enumerate(old)}
    if m["type"] == "Unigram":
        m["vocab"] = [m["vocab"][o] for o in old if o < len(vocab)]
        m["unk_id"] = new[m["unk_id"]]
    else:
        m["vocab"] = {vocab[o]: n for n, o in enumerate(old) if o < len(vocab)}
    for a in t["added_tokens"]:
        a["id"] = new[a["id"]]
    pp = t["post_processor"]
    if pp is not None:
        assert pp["type"] == "TemplateProcessing", f"post-processor {pp['type']} is not handled"
        for s in pp["special_tokens"].values():
            s["ids"] = [new[i] for i in s["ids"]]
    return old


def prune(hf_dir, out, lines, top):
    tok = AutoTokenizer.from_pretrained(hf_dir)
    t = json.load(open(os.path.join(hf_dir, "tokenizer.json"), encoding="utf-8"))
    model = AutoModelForTokenClassification.from_pretrained(hf_dir, dtype=torch.float32)
    emb = model.get_input_embeddings()
    os.makedirs(out, exist_ok=True)
    seen = cached_pieces(tok, hf_dir, out, emb.num_embeddings, lines)
    old = prune_tokenizer(t, seen, top)
    new = {int(o): n for n, o in enumerate(old)}
    w = emb.weight.data
    if old[-1] >= len(w):  # an added token the model has no row for: give it zeros
        w = torch.cat([w, w.new_zeros(int(old[-1]) + 1 - len(w), w.shape[1])])
    emb.weight = torch.nn.Parameter(w[torch.as_tensor(old)].clone())
    emb.num_embeddings = len(old)
    if emb.padding_idx is not None:
        emb.padding_idx = new[emb.padding_idx]
    model.config.vocab_size = len(old)
    for k in ("pad_token_id", "bos_token_id", "eos_token_id", "cls_token_id", "sep_token_id"):
        if isinstance(getattr(model.config, k, None), int):
            setattr(model.config, k, new[getattr(model.config, k)])
    model.save_pretrained(out)
    Tokenizer.from_str(json.dumps(t)).save(os.path.join(out, "tokenizer.json"))
    for f in ("tokenizer_config.json", "special_tokens_map.json", "run_info.json"):
        if os.path.exists(os.path.join(hf_dir, f)):
            shutil.copy(os.path.join(hf_dir, f), out)
    run_cfg = os.path.join(hf_dir, "..", "config.yaml")  # repostal_training.bundle reads the run config there
    if os.path.exists(run_cfg) and not os.path.exists(os.path.join(out, "..", "config.yaml")):
        shutil.copy(run_cfg, os.path.join(out, ".."))
    np.save(os.path.join(out, "kept_ids.npy"), old)
    return {"lines_per_source": lines, "top": top, "vocab": len(seen), "seen": int(seen.sum()),
            "kept": len(old)}


def check_refs(hf_dir, limit):
    """Stop early when reference predictions (HF_DIR/eval/preds) were made on another set file,
    are incomplete, or cover fewer rows than the check."""
    unverified = []
    for s in HELDOUT + ("real",):
        path = os.path.join(hf_dir, "eval", "preds", f"{s}.jsonl")
        if os.path.exists(path):
            have, rows = len(read_preds(path)), len(load_set(s, limit))
            if not verify(path, s, set_path(s), have):
                unverified.append(path)
            if have < rows:
                raise SystemExit(f"{path} has {have} predictions for {rows} rows of {s}: run "
                                 f"repostal_training.eval.predict again without --limit, or pass --check-limit {have}")
    warn_unverified(unverified)


def check(hf_dir, out, old, limit, threads=2):
    """Per set and script: rows, encodings equal, predictions equal (see the module text)."""
    tok_a, tok_b = AutoTokenizer.from_pretrained(hf_dir), AutoTokenizer.from_pretrained(out)
    remap = np.full(max(int(old.max()), *tok_a.get_vocab().values()) + 1, -1)  # -1: dropped
    remap[old] = np.arange(len(old))
    pa = pb = None
    rep, preds = {}, os.path.join(hf_dir, "eval", "preds")
    for s in HELDOUT + ("real",):
        rows = load_set(s, limit)
        meta = describe(s, set_path(s), len(rows), limit)
        texts = [r["text"] for r in rows]
        changed = []
        for a in range(0, len(texts), BATCH):
            ia, ib = encode_ids(tok_a, texts[a:a + BATCH]), encode_ids(tok_b, texts[a:a + BATCH])
            changed += [a + i for i, (x, y) in enumerate(zip(ia, ib)) if remap[x].tolist() != y]
        if changed and pa is None:
            pa, pb = Predictor(hf_dir, threads=threads), Predictor(out, threads=threads)
        ra = pa.predict_texts([texts[i] for i in changed]) if changed else []
        rb = pb.predict_texts([texts[i] for i in changed]) if changed else []
        diff = {i: b for i, a, b in zip(changed, ra, rb) if a != b}
        changed = set(changed)
        by = collections.defaultdict(collections.Counter)
        for i, t in enumerate(texts):
            for k in ("all", script_of(t)):
                by[k]["rows"] += 1
                by[k]["ids_equal"] += i not in changed
                by[k]["pred_equal"] += i not in diff
        rep[s] = {k: {**c, "agree": c["pred_equal"] / c["rows"]} for k, c in
                  sorted(by.items(), key=lambda kv: -kv[1]["rows"])}
        print(s, rep[s]["all"], flush=True)
        if not os.path.exists(os.path.join(preds, f"{s}.jsonl")):
            continue
        ref = read_preds(os.path.join(preds, f"{s}.jsonl"))[:len(rows)]
        new = list(ref)  # pruned = reference with the pruned model's differing rows
        for i, (spans, lab) in diff.items():
            new[i] = {"id": rows[i]["id"], "raw": merge_spans(texts[i], spans, lab)} if s == "real" else lab
        write_preds(os.path.join(out, "eval", "preds", f"{s}.jsonl"), new, meta)
        if s == "real":
            q = {r["id"]: r for r in rows}
            sa, sb = (score_real(q, {p["id"]: p["raw"] for p in x}) for x in (ref, new))
        else:
            sa, sb = score(rows, ref), score(rows, new)
            rep[s]["per_script_four_field"] = {
                k: [v["four_field"], sb["per_script"][k]["four_field"]] for k, v in sa["per_script"].items()}
        keys = ("four_field", "four_field_lenient", "full_parse", "strict", "lenient")
        rep[s]["scores"] = {"unpruned": {k: sa[k] for k in keys if k in sa},
                            "pruned": {k: sb[k] for k in keys if k in sb}}
        print(s, rep[s]["scores"], flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser(prog="python -m repostal_training.prune")
    ap.add_argument("hf_dir")
    ap.add_argument("out")
    ap.add_argument("--lines", type=int, default=0, help="lines read from each source (0: all)")
    ap.add_argument("--top", type=int, default=0, help="also keep the N most likely pieces")
    ap.add_argument("--check-limit", type=int, help="check the first N rows of each test set")
    ap.add_argument("--check-only", action="store_true", help="OUT_DIR exists; only check")
    ap.add_argument("--threads", type=int, default=2, help="PyTorch threads for the check")
    a = ap.parse_args()
    report = os.path.join(a.out, "prune.json")
    check_refs(a.hf_dir, a.check_limit)
    rep = json.load(open(report)) if a.check_only else prune(a.hf_dir, a.out, a.lines, a.top)
    old = np.load(os.path.join(a.out, "kept_ids.npy"))
    print(f"kept {len(old)} pieces", flush=True)
    rep["check"] = check(a.hf_dir, a.out, old, a.check_limit, a.threads)
    total = collections.defaultdict(collections.Counter)  # over every set
    for d in rep["check"].values():
        for k, c in d.items():
            if "rows" in c:
                total[k].update({x: c[x] for x in ("rows", "ids_equal", "pred_equal")})
    rep["agree"] = {k: {**c, "agree": c["pred_equal"] / c["rows"]}
                    for k, c in sorted(total.items(), key=lambda kv: -kv[1]["rows"])}
    json.dump(rep, open(report, "w"), indent=1)
    for k, c in rep["agree"].items():
        print(f"{k:12s} {c['rows']:8d} rows, predictions equal {c['agree']:.3%}")
    if rep["agree"]["all"]["agree"] < MIN_AGREE:
        raise SystemExit(f"predictions equal on less than {MIN_AGREE:.1%}: keep more pieces (--top)")


if __name__ == "__main__":
    main()
