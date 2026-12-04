# What was tried before

Everything below was built, measured and then removed on 2026-12-03, before the first
release; its code is not part of this repository. The tables here are the numbers it
produced.

## Hashed taggers with a hand-written Rust kernel (phase 0 and the GPU run)

The first design: hashed feature tables (xxh3 of word, affix and shape features) with a
small body (linear; window MLP; dilated convolutions; later a 4-layer, width-256
transformer, "attn_m") and a CRF, trained by a custom PyTorch loop with exact resume,
exported to a flat weights file and run by a hand-written Rust kernel (AVX2, int8 table
and hidden layer).

Phase 0 (six small CPU runs, 2.5 hours each, under one pass over a 10 M-line sample):

| model | clean full parse | noisy2 | noisy3 | real all parts | µs median (kernel) | size (int8; libpostal: model files on disk) |
|---|---:|---:|---:|---:|---:|---:|
| libpostal default | 86.93 | 63.64 | 37.6 | 72.68 | 119.8 | 1.87 GB |
| libpostal senzing | 97.76 | 64.25 | 41.1 | 73.31 | 122.2 | 2.98 GB |
| linear, 2^21 rows | 94.64 | 88.97 | 52.2 | 73.23 | 10.9 | 50.3 MB |
| window, 2^20 rows | 95.88 | 91.71 | 58.8 | 74.92 | 14.4 | 37.8 MB |
| conv, 2^20 rows | 95.44 | 91.15 | 58.4 | 74.68 | 11.0 | 37.8 MB |

(µs: the tuned kernel, one pinned core; libpostal through its Python binding.) The
kernel was 8 to 11 times faster than libpostal in 2 % of the memory, and reproduced
PyTorch's labels on 100 % of clean lines. Accuracy was the problem: clean stayed 2 to 3
points under libpostal's Senzing model, and the curves gained only 0.3 to 0.5 points per
doubling of data. Japanese real addresses were 54 points behind (ward convention).

GPU run, 2026-12-03: window, conv and attn_m students on the full published files plus
generated data (250 M lines planned per student). Its students were dropped with the
stack before final evaluation.

The data-mix comparison of that run (window tagger, 30 M lines per mix) still informs
the standard models' data mix: `docs/results.md`.

## Custom teacher and distillation

A teacher inside the custom loop: mDeBERTa-v3-base with a token head and the students'
CRF, fine-tuned, then distilled into the hashed students (KL on per-word label
distributions, a = 0.5, T = 2). The whole path ran end to end on CPU; its GPU cost
estimate was about 100 GPU-hours to fine-tune on 12 M lines at about 700 lines/s, the
tokeniser on the host being the limit. The standard
models now fine-tune such encoders directly; `training/repostal_training/model.py` keeps optional
distillation from a trained token classifier.

## GPU-run fast tier (dropped before final evaluation)

All three trained on mix (b): published plus generated at 0.25, with places.

| model | lines | clean full parse | noisy3 full parse | real strict / lenient | speed | size |
|---|---:|---:|---:|---:|---:|---:|
| window (hashed embeddings + window MLP, Rust kernel) | 150 M | 96.13 | 53.73 | 80.25 / 81.53 | 15 µs median (int8, Rust) | 76 MB int8 |
| conv (dilated convolutions, Rust kernel) | 150 M | 95.80 | 53.88 | 81.81 / 83.44 | 12 µs median | 76 MB int8 |
| attn_m (4-layer, 256-wide transformer on hashed embeddings) | 60 M | 97.07 (20k-row monitor) | 62.32 (monitor) | not scored | 2.4 ms median f32 ONNX | 268 MB f32 (table not quantised) |

The shared-scorer four-field scores of window and conv are in `docs/results.md`.

## Why it was dropped

The project moved to standard tooling (Hugging Face transformers, Lightning, ONNX Runtime)
over custom infrastructure, and latency was relaxed enough for small transformers on
CPU. The custom stack's remaining value, speed, did not make up for the accuracy gap.
What stays from it: the word splitter and the label-preserving noise (`training/native/`), the
held-out split, the 2017 relabel rules and the test sets (`training/repostal_training/data/`), and the scorer
(`training/repostal_training/eval/`).
