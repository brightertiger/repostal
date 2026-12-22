# repostal training

Everything that makes the repostal models: data preparation, fine-tuning (transformers +
Lightning), ONNX export, vocabulary pruning, bundling and scoring. The package that runs
the models is the repository root (`src/repostal`); results are in `../docs/results.md`
and what was tried before in `../docs/history.md`. A small multilingual transformer token
classifier is fine-tuned on libpostal's published training files plus generated
addresses; no libpostal code is used, only its published training files and label names.

## Layout

| path | what |
|---|---|
| `repostal_training/` | training, export, pruning, bundling and scoring steps (`train`, `model`, `export`, `prune`, `bundle`, `score_bundle`) |
| `repostal_training/data/` | builds training shards and test sets from the published and generated files; the training data loader (`loader`) |
| `repostal_training/eval/` | label set, test-set paths, the scorer, the real-address score, a model's predictions (`predict`), libpostal baselines |
| `configs/` | one config per training run, over what they share in `base.yaml` |
| `native/` | Rust used by training (a Cargo workspace): the word splitter, label-preserving noise and label projection (`repostal`), its Python binding (`repostal-py`), the pass-1 sampler and shard tool (`repostal-data`) |
| `scripts/` | machine and data steps: bootstrap, downloads, the pass-1 pool, push data |
| `tests/` | behaviour tests: the scorer, the line parser and pinned split, prediction sidecars, config resolution (the Rust tests are in `native/repostal/tests`) |

## Set up a machine

Ubuntu (with a CUDA driver for training). Copy `scripts/bootstrap.sh` to it, then:

    bash bootstrap.sh                          # or, in a copied checkout: bash training/scripts/bootstrap.sh --no-clone

It installs packages and Rust, clones into `~/repostal`, starts the published-file
downloads in tmux (`fetch_sz`, `fetch_ia`; Senzing is then shuffled into
`data/raw/sz_shuf`, marked by `data/raw/sz_shuf/.complete`; the 2017 files land in
`data/raw/ia2017`, done when its `fetch.log` ends with `FETCH_DONE`; after `FETCH_INCOMPLETE`
run bootstrap again), creates `training/.venv`
from `requirements.txt`, installs this directory into it (`pip install -e training` from the
repository root, or `pip install -e .` here), builds the Rust tools and the binding and runs
the tests.

Every command below runs from `training/` with that virtualenv active
(`source .venv/bin/activate`). Paths in configs and arguments are relative to `training/`;
data lives in `data/`, runs in `runs_std/` (both ignored by git).

## Prepare data

1. **Published files** (bootstrap does this):
   `bash scripts/fetch_files.sh data/raw/sz120 sz120`, `bash scripts/fetch_files.sh data/raw/ia2017 ia2017`,
   then `native/target/release/repostal-shard data/raw/sz_shuf 512 20261203 THREADS data/raw/sz120/*.tsv.tgz`.
   `repostal-shard` writes a `.manifest` in the output directory and refuses to resume when K,
   SEED or the input list differ. Directories made before the manifest was added have none:
   regenerate into a new directory.
2. **Held-out split** (once; it fixes the held-out region that training skips):
   `bash scripts/run_pool.sh` (pass 1 into `data/pool`: each published file once, with the
   sampler and byte cap the 2026-12-03 pool used; it exits with an error when a source failed, and a
   rerun repeats only those), then `python -m repostal_training.data.build_splits data/pool data/splits 10000000 200000`.
3. **2017 label convention** (once; the result is committed as
   `repostal_training/data/relabel_2017.json`):
   `python -m repostal_training.data.conventions data/pool data/conventions.json`, then
   `python -m repostal_training.data.relabel_rules data/conventions.json data/pool repostal_training/data/relabel_2017.json data/relabel_counts.json`.
4. **Generated data** (the data generator's output `GEN` and work directory `WORK`, a venv
   with `h3` and `pyarrow`, and `SPIKE`, the directory of the real-address set): drop
   proprietary-licence lines and anything in or near the real-address set, then shuffle
   (training reads files in order):

       python -m repostal_training.data.filter_gen GEN WORK data/gen_f SPIKE/overture_raw.jsonl
       python -m repostal_training.data.shuffle_shards data/gen_f/all_shuf 16 20261203 data/gen_f/all/*.tsv.gz
       python -m repostal_training.data.shuffle_shards data/gen_f/noplaces_shuf 16 20261203 data/gen_f/noplaces/*.tsv.gz

   (`noplaces`: without Overture places lines.) The 2026-12-03 run used exactly these
   commands (seed 20261203), so a rerun gives the same line order.
5. **Test sets** into `data/sets`:

       python -m repostal_training.data.build_sets --gen GEN --spike SPIKE

   clean, noisy1, noisy2 (training-style noise), noisy3 (independent noise,
   `repostal_training/data/hard_noise.py`; version 2, see `build_sets.py`), fresh (the generator's held-out lines), real (5,000 Overture
   places x six text forms). Held-out rows carry `source`: `2017`, `senzing`, `both`,
   `gen-addresses`, `gen-places`, `geonames-short`. `--sets` builds a subset.
6. **To the training machine** (from the machine that holds the data):
   `scripts/push_data.sh USER@HOST PORT`.
7. **libpostal baselines** (in a venv with the `postal` binding, once per libpostal model):
   `python -m repostal_training.eval.libpostal_preds data/sets data/base/default/preds`, then
   `python -m repostal_training.eval.score data/base/default/preds`.

## Train

    python -m repostal_training.train configs/std_minilm.yaml                  # -> runs_std/std_minilm
    python -m repostal_training.train configs/std_minilm.yaml --resume last    # resume a stopped run
    python -m repostal_training.train configs/NEW.yaml --init-from runs_std/std_minilm/hf_best

The last line continues from a trained model with new data: copy a config to `NEW.yaml`
with a new `name` and changed `sources`. A config holds what differs from its `base`
(`configs/base.yaml`, a path relative to the config); a key replaces the base's whole value, so
`sources` or `distill` is given in full. The resolved config is saved as `runs_std/NAME/config.yaml`.

`init_from` is the saved model directory a run starts from instead of the Hub's `model`. The
distilled configs set it, so train in this order: `std_mdeberta` (the teacher), then
`std_minilm` before `std_minilm6_distil`, and `std_mmbert`, `std_mmbert_distil`,
`std_mmbert6_distil`. `--init-from` overrides it, `--set init_from=null` turns it off, and a
directory that does not exist stops the run before training.

`--set key=value` overrides a config value: unknown keys are rejected and values are coerced to
the existing type. `--set a=1 b=2` and `--set a=1 --set b=2` are the same. `hf_best` may be the final step,
because one validation runs after training ends. To
copy a remote run here: `rsync -a USER@HOST:repostal/training/runs_std/std_minilm/ runs_std/std_minilm/`.

transformers 5 loads mDeBERTa-v3's Hub weights as float16, and AdamW on float16 weights gives NaN at once. `repostal_training/model.py` therefore loads every model with `dtype=float32`; bf16 comes only from Lightning's mixed precision. This is the likely reason the earlier custom teacher stalled.

ONNX export uses `torch.onnx` plus ONNX Runtime quantisation rather than `optimum`: optimum-onnx 0.1.0 needs transformers below 4.58, and this stack pins transformers 5.

## Evaluate, export, bundle

The 0.1.0 release, as it was made. Small: the 6-layer MiniLM, vocabulary pruned, int8.

    R=runs_std/std_minilm6_distil
    python -m repostal_training.eval.predict $R/hf_best --device cuda          # -> hf_best/eval/{preds,scores.json}
    python -m repostal_training.prune $R/hf_best $R/hf_pruned --top 60000      # -> pruned model + tokenizer.json, prune.json
    python -m repostal_training.export $R/hf_pruned                            # -> hf_pruned/onnx/model{,.int8,.int8_ffn_f32}.onnx, export.json
    python -m repostal_training.bundle $R/hf_pruned release/repostal-small --onnx $R/hf_pruned/onnx/model.int8.onnx \
      --name repostal-small --version 0.1.0 --licence CC-BY-4.0
    python -m repostal_training.score_bundle release/repostal-small $R/score/int8_long --sets clean noisy3 fresh real --limit 20000
    cp ../docs/model-cards/repostal-small.md release/repostal-small/README.md

Large: the mDeBERTa model, unpruned, int8 with the feed-forward layers kept in float
(`model.int8_ffn_f32.onnx`; plain int8 costs it accuracy):

    R=runs_std/std_mdeberta
    python -m repostal_training.export $R/hf_best
    python -m repostal_training.bundle $R/hf_best release/repostal-large --onnx $R/hf_best/onnx/model.int8_ffn_f32.onnx \
      --name repostal-large --version 0.1.0 --licence CC-BY-4.0
    python -m repostal_training.score_bundle release/repostal-large $R/score/int8_ffn_f32 --sets clean noisy3 fresh real --limit 5000
    cp ../docs/model-cards/repostal-large.md release/repostal-large/README.md

`python -m repostal_training.eval.score PRED_DIR` rescores saved predictions without a model.
Predictions are matched to rows by position, so each `preds/<set>.jsonl` has a `<set>.meta.json`
beside it: the set's name, version (from `data/sets/build.json`) and SHA-256, the number of rows
and the `--limit`. Scoring and `prune` stop when the set file has changed since, or when rows are
missing. A file without one (made before this check) gets a warning, and scores the set's first
rows when it is shorter than the set. That is also how to score a file cut by hand: copy it
without its `.meta.json` (the libpostal rows in the model cards are its saved predictions cut to
the same rows).

An evaluation writes `preds/<set>.jsonl` (with `<set>.meta.json`) and `scores.json` into `HF_DIR/eval`, or with `--onnx`
into `eval/` beside the ONNX file (`--out` overrides both): full parse, token accuracy,
per-label F1, the four-field score (city, state, country and postcode all right, by word position; strict
and ward-lenient) overall and by country, script, source and noise op, and the
real-address score (by normalised field text; strict and ward-lenient).

`repostal_training/prune.py` shrinks the vocabulary for the shipped model: it keeps the pieces that
`data/splits/train.tsv` and the generated shards (with places lines) produce under training's
noise (`noise_weights` of the run's saved `config.yaml`) and encoding, plus every special, single-character and byte-fallback piece (`--top N`
adds the N most likely pieces), slices the embedding rows and writes a tokenizer.json with
remapped ids next to the model. It caches the counted pieces in `seen.npy`, writes `seen.json`
beside it and recounts when the parameters differ. Rows that encode the same give bit-identical logits, so the
check runs only the changed rows through both models; `prune.json` has the agreement per set
and per script and the scores of both (from `hf_best/eval/preds`). It exits with an error
below 99.9 % agreement. Unigram (XLM-R) and BPE with byte fallback (Gemma, mmBERT) are handled.

`repostal_training/bundle.py` writes the bundle only if the package's own encoding matches
training's on 99.9 % of each held-out test set (`--limit N` checks the first N rows; the
real-address set is checked only when `--sets` names it). `repostal.json` records the training
commit as `commit` (from `run_info.json`, which `prune` carries over) and the commit at bundling
as `bundle_commit`.
`repostal_training/score_bundle.py` scores a bundle the way a user runs it: `repostal.Parser`, one
address per run, one thread (ONNX Runtime's dynamic int8 results depend on the batch, so a
batched `repostal_training.eval.predict --onnx` run does not give the shipped int8 numbers). It writes
`preds/`, `scores.json` and `speed.json` (median and p99 ms per address, bundle MB).

## Tests

    cargo test --release --manifest-path native/Cargo.toml -p repostal     # training-line fixture (native/repostal/tests)
    cd native/repostal-py && maturin develop --release && cd ../..         # rebuild the binding after a Rust change
    python tests/test_scorer.py                                            # the scorer on hand-checked rows
    pytest tests                                                           # all of tests/ (needs numpy, PyYAML, xxhash)
    pytest ../tests                                                        # the package on the default model (downloads it)
    REPOSTAL_TEST_BUNDLE=release/repostal-small pytest ../tests            # ... or on a local bundle

The held-out rule and line rendering have changed in Rust: rebuild the `repostal_py` binding
(the `maturin develop` line above) before the next training or set-building run.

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
| tables | `../docs/results.md` |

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
Rows of `../docs/results.md` on `fresh`, `real` or generated data therefore cannot be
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

Code: MIT (`../LICENSE`).
