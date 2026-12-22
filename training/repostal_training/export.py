"""ONNX export + ONNX Runtime dynamic int8 quantization of a saved HF directory, with file
sizes, CPU latency of a whole parse (tokenizers + ORT session + argmax, mapped back to
repostal's word tokens; one thread, batch 1) and agreement of those same parses with PyTorch
on clean rows (dynamic int8 gives other outputs on padded batches than on single rows).

  python -m repostal_training.export HF_DIR [--out DIR] [--rows 2000]

optimum's exporter needs transformers < 4.58 (optimum-onnx 0.1.0), and the repo is on
transformers 5, so the export is torch.onnx.export; quantization is
onnxruntime.quantization.quantize_dynamic. The shipped models are exported after
repostal_training.prune, so sizes are measured on the pruned model, not estimated.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .eval import LABEL_ID, load_set

from .eval.predict import Predictor


FFN = ("intermediate/dense", "output/dense", "/mlp/")  # BERT / DeBERTa / ModernBERT names


class _Logits(torch.nn.Module):
    def __init__(self, model, names):
        super().__init__()
        self.model, self.names = model, names

    def forward(self, *xs):
        return self.model(**dict(zip(self.names, xs))).logits


def export(hf_dir, out):
    tok = AutoTokenizer.from_pretrained(hf_dir)
    model = AutoModelForTokenClassification.from_pretrained(
        hf_dir, attn_implementation="eager", dtype=torch.float32).eval()
    enc = tok(["Lerchenrain", "20", ",", "8046", "Zürich"], is_split_into_words=True, return_tensors="pt")
    names = [n for n in tok.model_input_names if n in enc]
    f32 = os.path.join(out, "model.onnx")
    axes = {n: {0: "batch", 1: "seq"} for n in names + ["logits"]}
    torch.onnx.export(_Logits(model, names), tuple(enc[n] for n in names), f32, input_names=names,
                      output_names=["logits"], dynamic_axes=axes, opset_version=17, dynamo=False)
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    # Two int8 variants: everything (embeddings, attention, FFN, head), and the same with the
    # feed-forward MatMuls kept in f32 (int8 FFNs cost the most agreement with PyTorch)
    mm = [n.name for n in onnx.load(f32, load_external_data=False).graph.node if n.op_type == "MatMul"]
    ffn = [n for n in mm if "attention" not in n and any(s in n for s in FFN)]
    paths = {"f32": f32}
    for tag, skip in (("int8", []), ("int8_ffn_f32", ffn)):
        paths[tag] = os.path.join(out, f"model.{tag}.onnx")
        quantize_dynamic(f32, paths[tag], weight_type=QuantType.QInt8, per_channel=True,
                         reduce_range=True, nodes_to_exclude=skip)
    return paths, model.config.vocab_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("--out")
    ap.add_argument("--rows", type=int, default=2000)
    a = ap.parse_args()
    out = a.out or os.path.join(a.hf_dir, "onnx")
    os.makedirs(out, exist_ok=True)
    paths, vocab = export(a.hf_dir, out)
    rep = {"vocab": vocab}
    rows = load_set("clean", a.rows)
    texts = [r["text"] for r in rows]
    ref = Predictor(a.hf_dir, threads=2).predict_rows(rows)
    for tag, path in paths.items():
        size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)
                   if f.startswith(os.path.basename(path)))
        p = Predictor(a.hf_dir, onnx=path, threads=1)
        ms, got = [], []
        for t in texts:
            t0 = time.perf_counter()
            parsed = p.parse(t)
            ms.append((time.perf_counter() - t0) * 1000)
            got.append([LABEL_ID.get(l) for _, _, l in parsed])
        agree = sum(x == y for g, r in zip(got, ref) for x, y in zip(g, r)) / sum(len(r) for r in ref)
        rep[tag] = {"mb": size / 1e6, "ms_median": float(np.median(ms)), "ms_p99": float(np.percentile(ms, 99)),
                    "agree_torch": agree}
        print(tag, rep[tag], flush=True)
    json.dump(rep, open(os.path.join(out, "export.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
