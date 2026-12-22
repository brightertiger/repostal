"""Evaluate a saved HF model (PyTorch) or its ONNX export with the shared scorer.
Predictions are mapped to repostal's word tokens (first-piece label per word).

  python -m repostal_training.eval.predict HF_DIR [--onnx MODEL.onnx] [--sets clean noisy3 fresh real ...]
         [--limit N] [--device cpu|cuda] [--threads 2] [--batch 64] [--out DIR]

Sets: every set in data/sets by default (real = the real-address set). Writes
OUT/preds/<set>.jsonl (word label ids per row; real.jsonl: the parsed parts per query),
each with its <set>.meta.json (repostal_training.eval.sidecar), and OUT/scores.json
(repostal_training.eval.score); OUT defaults to HF_DIR/eval, or with --onnx to eval/ beside MODEL.onnx (prune.py reads HF_DIR/eval as the PyTorch reference). A word the model
never saw (cut off at the maximum length) gets no label (null). To rescore saved predictions
without the model: python -m repostal_training.eval.score OUT/preds.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from . import HELDOUT, LABELS, load_set, set_path
from .real import load_queries
from .score import headline, score_dir, write_preds, write_real_preds
from .sidecar import describe

from ..constants import MAX_LENGTH
from ..data.loader import encode_pieces, pieces


class Predictor:
    """Word labels for texts from a PyTorch model or an ONNX Runtime session."""

    def __init__(self, hf_dir, onnx=None, device="cpu", threads=1, max_length=MAX_LENGTH):
        self.tok = AutoTokenizer.from_pretrained(hf_dir)
        self.max_length = max_length
        if onnx:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
            self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
            self.names = [i.name for i in self.sess.get_inputs()]
            self.model = None
        else:
            torch.set_num_threads(threads)
            self.device = device
            self.model = AutoModelForTokenClassification.from_pretrained(
                hf_dir, dtype=torch.float32).to(device).eval()

    def logits(self, enc):
        if self.model is None:
            return self.sess.run(None, {n: enc[n].astype(np.int64) for n in self.names})[0]
        with torch.no_grad():
            t = {k: torch.from_numpy(v).to(self.device) for k, v in enc.items()}
            return self.model(**t).logits.float().cpu().numpy()

    def predict(self, texts):
        """-> per text: (word byte spans, word label ids; None for a word the model never saw)."""
        toks, encs = [], []
        for t in texts:
            strs, isword, spans = pieces(t)
            e = encode_pieces(self.tok, strs, isword, None, self.max_length)
            toks.append(spans)
            encs.append(e)
        wid = [e.pop("labels") for e in encs]
        batch = self.tok.pad(encs, return_tensors="np")
        pred = self.logits(batch).argmax(-1)
        out = []
        for spans, w, p in zip(toks, wid, pred):
            lab = [None] * len(spans)
            for wi, q in zip(w, p):
                if wi >= 0:
                    lab[wi] = int(q)
            out.append((spans, lab))
        return out

    def parse(self, text):
        """[(start_byte, end_byte, label name or None)] of one text."""
        spans, lab = self.predict([text])[0]
        return [(a, b, None if l is None else LABELS[l]) for (a, b), l in zip(spans, lab)]

    def predict_texts(self, texts, batch=64):
        """(word spans, word label ids) per text, batched by length."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        for a in range(0, len(order), batch):
            idx = order[a:a + batch]
            for i, r in zip(idx, self.predict([texts[i] for i in idx])):
                out[i] = r
        return out

    def predict_rows(self, rows, batch=64):
        """Word label ids per eval row, batched by length."""
        return [lab for _, lab in self.predict_texts([r["text"] for r in rows], batch)]



def merge_spans(text, spans, lab):
    """[(text, label)] with consecutive words of one label merged into one slice of the text,
    as a parser returns its parts: 東京都 stays one city instead of three ideographs joined by
    spaces, which the real-address score would count wrong. Words without a label are left out."""
    b, out = text.encode(), []
    for (x, y), l in zip(spans, lab):
        if out and out[-1][2] == l:
            out[-1][1] = y
        else:
            out.append([x, y, l])
    return [(b[x:y].decode("utf-8", "replace"), LABELS[l]) for x, y, l in out if l is not None]

def main():
    ap = argparse.ArgumentParser(prog="python -m repostal_training.eval.predict")
    ap.add_argument("hf_dir")
    ap.add_argument("--onnx")
    ap.add_argument("--sets", nargs="*")
    ap.add_argument("--limit", type=int, help="score the first N rows of each held-out set")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out")
    a = ap.parse_args()
    sets = a.sets or [s for s in HELDOUT + ("real",) if os.path.exists(set_path(s))]
    out = a.out or os.path.join(os.path.dirname(a.onnx) if a.onnx else a.hf_dir, "eval")
    pred_dir = os.path.join(out, "preds")
    p = Predictor(a.hf_dir, a.onnx, a.device, a.threads)
    for s in sets:
        t0 = time.time()
        if s == "real":
            Q = load_queries()
            meta = describe(s, set_path(s), len(Q))
            parsed = p.predict_texts([q["text"] for q in Q.values()], a.batch)
            raws = {}
            for (i, q), (spans, lab) in zip(Q.items(), parsed):
                raws[i] = merge_spans(q["text"], spans, lab)
            write_real_preds(os.path.join(pred_dir, "real.jsonl"), raws, meta)
        else:
            rows = load_set(s, a.limit)
            meta = describe(s, set_path(s), len(rows), a.limit)
            write_preds(os.path.join(pred_dir, f"{s}.jsonl"), p.predict_rows(rows, a.batch), meta)
        print(s, f"predicted in {time.time() - t0:.0f}s", flush=True)
    scores = score_dir(pred_dir, sets)
    json.dump(scores, open(os.path.join(out, "scores.json"), "w"), indent=1, ensure_ascii=False)
    print(headline(scores))


if __name__ == "__main__":
    main()
