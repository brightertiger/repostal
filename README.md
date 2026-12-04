# repostal

An address parser: text in, labelled parts out (house number, road, unit, postcode,
suburb, city, state, country, ...). A small multilingual transformer token classifier,
fine-tuned on libpostal's published training files plus generated addresses, run on
CPU with ONNX Runtime. No libpostal code at run time; only its published training
files and label names are used. Results: `docs/results.md`; what was tried before:
`docs/history.md`.

## Install and use

The package is in `python/` (see `python/README.md`); it downloads the default model,
`brightertiger/repostal-small` on the Hugging Face Hub, on first use:

    pip install repostal
    repostal parse "221B Baker Street, London NW1 6XE, UK"

```python
import repostal
parser = repostal.Parser()                     # or Parser("large"), or Parser("/path/to/bundle")
parser.parse("221B Baker Street, London NW1 6XE, UK").to_dict()
```

A bundle is made from a trained model by `training/bundle.py` (below). The model cards on
the Hub are kept in `docs/model-cards/`.

## Layout

| folder | what |
|---|---|
| `python/` | the package people install |
| `training/` | fine-tuning (transformers + Lightning), ONNX export, evaluation, bundling; one config per run in `training/configs/` |
| `prep/` | builds training shards and test sets from the published and generated files |
| `repostal_eval/` | label set, test-set paths, the scorer, the real-address score, libpostal baselines |
| `crates/` | Rust used by training: the word splitter, label-preserving noise and label projection (`repostal`), its Python binding (`repostal-py`), the pass-1 sampler and shard tool (`repostal-data`) |
| `scripts/` | training-machine steps: bootstrap, push data |
| `tests/` | the scorer's behaviour test (the Rust fixture test is in `crates/repostal/tests`, the package's in `python/tests`) |
| `docs/` | results, history, the models' Hub cards |

## Set up a machine

Ubuntu (with a CUDA driver for training). Copy `scripts/bootstrap.sh` to it, then:

    bash bootstrap.sh                          # or, in a copied checkout: bash scripts/bootstrap.sh --no-clone

It installs packages and Rust, clones into `~/repostal`, starts the published-file
downloads in tmux (`fetch_sz`, `fetch_ia`; Senzing is then shuffled into
`data/raw/sz_shuf`, marked by `data/raw/sz_shuf/.complete`; the 2017 files land in
`data/raw/ia2017`, done when its `fetch.log` says `FETCH_DONE`), creates `.venv` from
`training/requirements.txt`, builds the binding and runs the tests. Every command below
runs from the repository root; `python` is `.venv/bin/python`.

## Prepare data

1. **Published files** (bootstrap does this):
   `bash prep/fetch_files.sh data/raw/sz120 sz120`, `bash prep/fetch_files.sh data/raw/ia2017 ia2017`,
   then `target/release/repostal-shard data/raw/sz_shuf 512 20261203 THREADS data/raw/sz120/*.tsv.tgz`.
2. **Held-out split** (once; it fixes the held-out region that training skips):
   `bash prep/run_pool.sh` (pass 1 into `data/pool`: each published file once, with the
   sampler and byte cap the 2026-12-03 pool used), then `python prep/build_splits.py data/pool data/splits 10000000 200000`.
3. **2017 label convention** (once; the result is committed as `prep/relabel_2017.json`):
   `python prep/conventions.py data/pool data/conventions.json`, then
   `python prep/relabel_rules.py data/conventions.json data/pool prep/relabel_2017.json data/relabel_counts.json`.
4. **Generated data** (the data generator's output `GEN` and work directory `WORK`, a venv
   with `h3` and `pyarrow`, and `SPIKE`, the directory of the real-address set): drop
   proprietary-licence lines and anything in or near the real-address set, then shuffle
   (training reads files in order):

       python prep/filter_gen.py GEN WORK data/gen_f SPIKE/overture_raw.jsonl
       python prep/shuffle_shards.py data/gen_f/all_shuf 16 20261203 data/gen_f/all/*.tsv.gz
       python prep/shuffle_shards.py data/gen_f/noplaces_shuf 16 20261203 data/gen_f/noplaces/*.tsv.gz

   (`noplaces`: without Overture places lines.) The 2026-12-03 run used exactly these
   commands (seed 20261203), so a rerun gives the same line order.
5. **Test sets** into `data/sets`:

       python -m prep.build_sets --gen GEN --spike SPIKE

   clean, noisy1, noisy2 (training-style noise), noisy3 (independent noise,
   `prep/hard_noise.py`), fresh (the generator's held-out lines), real (5,000 Overture
   places x six text forms). Held-out rows carry `source`: `2017`, `senzing`, `both`,
   `gen-addresses`, `gen-places`, `geonames-short`. `--sets` builds a subset.
6. **To the training machine** (from the machine that holds the data):
   `scripts/push_data.sh USER@HOST PORT`.
7. **libpostal baselines** (in a venv with the `postal` binding, once per libpostal model):
   `python repostal_eval/libpostal_preds.py data/sets data/base/default/preds`, then
   `python -m repostal_eval.score data/base/default/preds`.

## Train

    python -m training.train training/configs/std_minilm.yaml                     # -> runs_std/std_minilm
    python -m training.train training/configs/std_minilm.yaml --resume last         # resume a stopped run
    python -m training.train training/configs/NEW.yaml --init-from runs_std/std_minilm/hf_best

The last line continues from a trained model with new data: copy a config to `NEW.yaml`
with a new `name` and changed `sources`. `--set key=value` overrides a config value. To
copy a remote run here: `rsync -a USER@HOST:repostal/runs_std/std_minilm/ runs_std/std_minilm/`.

transformers 5 loads mDeBERTa-v3's Hub weights as float16, and AdamW on float16 weights gives NaN at once. `training/model.py` therefore loads every model with `dtype=float32`; bf16 comes only from Lightning's mixed precision. This is the likely reason the earlier custom teacher stalled.

ONNX export uses `torch.onnx` plus ONNX Runtime quantisation rather than `optimum`: optimum-onnx 0.1.0 needs transformers below 4.58, and this stack pins transformers 5.

## Evaluate, export, bundle

The 0.1.0 release, as it was made. Small: the 6-layer MiniLM, vocabulary pruned, int8.

    R=runs_std/std_minilm6_distil
    python -m training.eval $R/hf_best --device cuda                 # -> hf_best/eval/{preds,scores.json}
    python -m training.prune $R/hf_best $R/hf_pruned --top 60000     # -> pruned model + tokenizer.json, prune.json
    python -m training.export $R/hf_pruned                           # -> hf_pruned/onnx/model{,.int8,.int8_ffn_f32}.onnx, export.json
    python -m training.bundle $R/hf_pruned release/repostal-small --onnx $R/hf_pruned/onnx/model.int8.onnx \
      --name repostal-small --version 0.1.0 --licence CC-BY-4.0
    python -m training.score_bundle release/repostal-small $R/score/int8_long --sets clean noisy3 fresh real --limit 20000
    cp docs/model-cards/repostal-small.md release/repostal-small/README.md

Large: the mDeBERTa model, unpruned, int8 with the feed-forward layers kept in float
(`model.int8_ffn_f32.onnx`; plain int8 costs it accuracy):

    R=runs_std/std_mdeberta
    python -m training.export $R/hf_best
    python -m training.bundle $R/hf_best release/repostal-large --onnx $R/hf_best/onnx/model.int8_ffn_f32.onnx \
      --name repostal-large --version 0.1.0 --licence CC-BY-4.0
    python -m training.score_bundle release/repostal-large $R/score/int8_ffn_f32 --sets clean noisy3 fresh real --limit 5000
    cp docs/model-cards/repostal-large.md release/repostal-large/README.md

`python -m repostal_eval.score PRED_DIR` rescores saved predictions without a model; a
prediction file shorter than its set scores the set's first rows (the libpostal rows in
the model cards are its saved predictions cut to the same rows).

An evaluation writes `preds/<set>.jsonl` and `scores.json`: full parse, token accuracy,
per-label F1, the four-field score (city, state, country and postcode all right; strict
and ward-lenient) overall and by country, script, source and noise op, and the
real-address score (strict and ward-lenient).

`training/prune.py` shrinks the vocabulary for the shipped model: it keeps the pieces that
`data/splits/train.tsv` and the generated shards (with places lines) produce under training's
noise and encoding, plus every special, single-character and byte-fallback piece (`--top N`
adds the N most likely pieces), slices the embedding rows and writes a tokenizer.json with
remapped ids next to the model. Rows that encode the same give bit-identical logits, so the
check runs only the changed rows through both models; `prune.json` has the agreement per set
and per script and the scores of both (from `hf_best/eval/preds`). It exits with an error
below 99.9 % agreement. Unigram (XLM-R) and BPE with byte fallback (Gemma, mmBERT) are handled.

`training/bundle.py` writes the bundle only if the package's own encoding matches
training's on 99.9 % of every test set (`--limit N` checks the first N rows).
`training/score_bundle.py` scores a bundle the way a user runs it: `repostal.Parser`, one
address per run, one thread (ONNX Runtime's dynamic int8 results depend on the batch, so a
batched `training.eval --onnx` run does not give the shipped int8 numbers). It writes
`preds/`, `scores.json` and `speed.json` (median and p99 ms per address, bundle MB).

## Tests

    cargo test --release -p repostal                          # training-line fixture (crates/repostal/tests)
    cd crates/repostal-py && maturin develop --release && cd ../..   # rebuild the binding after a Rust change
    python tests/test_scorer.py                               # the scorer on hand-checked rows
    pytest python/tests                                       # the package on the default model (downloads it)
    REPOSTAL_TEST_BUNDLE=release/repostal-small pytest python/tests   # ... or on a local bundle

## Where the numbers land

| what | where |
|---|---|
| training logs (Lightning CSV), checkpoints | `runs_std/NAME/logs/`, `runs_std/NAME/ckpt/` |
| trained model | `runs_std/NAME/hf/` (last), `hf_best/` (best on validation) |
| scores | `runs_std/NAME/hf_best/eval/scores.json`; ONNX: `hf_best/onnx/eval/scores.json` |
| export sizes and CPU latency | `runs_std/NAME/hf_best/onnx/export.json`; pruned: `hf_pruned/onnx/export.json` |
| pruning check (agreement per set and script, scores) | `runs_std/NAME/hf_pruned/prune.json` |
| scores and speed through the package | `runs_std/NAME/score/VARIANT/{scores,speed}.json` |
| libpostal | `data/base/{default,senzing}/scores.json` |
| tables | `docs/results.md` |

## Data and licences

Published sets: Senzing v1.2.0 (2025,
`https://public-read-libpostal-data.s3.amazonaws.com/v1.2.0/training_data/`) and
libpostal 2017-03-04 (`https://archive.org/download/libpostal-parser-training-data-20170304/`),
libpostal format (`language \t country \t token/label ...`). An address (its tokens
without labels and separators, casefolded) is held out when `xxh64(address, seed 7) mod
100 < 5`, so no address string is in both training and test data. The rule is on the
exact word string: another rendering of a held-out address (other abbreviations, order or
parts) can still be in training (about 0.7 % of the clean rows that have a road, house
number and postcode share all three with a training line), and the generated source is not filtered by it. Lines are
rendered as text a person would type and labels are projected onto the word splitter's
words (lines where that is not exact, about 0.1 %, are dropped).

**What this repository rebuilds.** From the published files and this repository alone: the
held-out split, the 2017 relabel rules, the test sets `clean`, `noisy1`, `noisy2` and
`noisy3`, and the published part of the training mix (Senzing and 2017 lines, weights 0.6
and 0.15 of 0.85 in the shipped models' configs, about 88 % of training lines). Not
included in 0.1.0: the data generator behind the generated lines (weight 0.1, about 12 %),
the `fresh` set (the generator's held-out lines) and the `real` set (5,000 Overture places
in six text forms, the `SPIKE` directory above), and with it the leak filter of step 4.
Rows of `docs/results.md` on `fresh`, `real` or generated data therefore cannot be
reproduced from this repository yet.

**Sources and their licences.** The 2017 files are OpenStreetMap (ODbL), GeoPlanet
(CC-BY), OpenAddresses (various, mostly CC-BY) and OpenAddresses UK (CC-BY). Senzing's
v1.2.0 training files (60 % of the mix; built from OpenStreetMap and OpenAddresses) are
linked from an Apache-2.0 repository, but no licence is stated on the files themselves.
Generated lines are built from Overture and GeoNames (CC-BY) data and keep their source
licence; lines from proprietary-licence sources are dropped.

**Weights.** The released models (`brightertiger/repostal-small` and
`brightertiger/repostal-large` on the Hugging Face Hub) are published under CC-BY-4.0, with
attribution to OpenStreetMap contributors, OpenAddresses, GeoNames, libpostal and Senzing.
The pretrained encoders they start from (Multilingual-MiniLM, mDeBERTa-v3) are MIT.
Whether weights trained on ODbL data carry further obligations is not settled; this
repository does not publish the training data itself.

Code: MIT.
