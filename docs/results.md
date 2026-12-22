# Results

Test sets: `README.md` ("Prepare data"). Four-field: the share of lines where city,
state, country and postcode are all right (each exactly the true span, by
word position, or correctly absent); strict / ward-lenient (a ward given as city_district also counts). Real: the
real-address set (30,000 strings), every Overture field present right (its normalised text
compared, since the truth has no word positions), strict /
ward-lenient. Full parse: every word label right.

## Standard models (GPU run, 2026-12-03)

One rented RTX 3090 (Vast.ai, $0.269 an hour) was billed from 10:17 to 03:27 UTC,
17.2 machine-hours or about $4.62. The last training run ended at 02:07; the rest was idle time.
Every standard model trained on mix e (below) with `training/configs/std_*.yaml`.

**Shipped models, as shipped.** int8 ONNX bundles with the vocabulary pruned, scored through
the `repostal` package (`python -m repostal_training.score_bundle`): one address per ONNX Runtime run, one
thread, on one core of a 4-core cloud VM. Clean, noisy3 and fresh are their first 20,000 rows
(the large model: 5,000), real is all 30,000. libpostal is scored on the full sets. The VM was
not verified quiet (other jobs may have used 2 cores), so read the ms as about ±20 %. The
teacher ships as the optional large model: int8 with its feed-forward layers in float
(`int8_ffn_f32`), not pruned; its float scores are in the second table. libpostal's size is its
address-parser model files on disk (default 1,873 MB, Senzing 2,983 MB); after loading, the
parser's resident memory is about 1.86 and 2.93 GB.

| model | clean 4f / full | noisy3 4f / full | fresh 4f | real strict / lenient | ms median (p99) | bundle MB |
|---|---:|---:|---:|---:|---:|---:|
| libpostal default (full sets) | 89.77 / 86.93 | 49.47 / 37.61 | 78.57 | 72.68 / 73.62 | 0.18 | 1,873 |
| libpostal Senzing (full sets) | 98.54 / 97.76 | 52.21 / 41.10 | 82.07 | 73.31 / 74.45 | 0.18 | 2,983 |
| **MiniLM-6 distilled (default, repostal-small)** | 97.20 / 96.28 | 75.21 / 71.41 | 93.38 | 81.89 / 83.79 | 6.7 (16.1) | 82 |
| **mDeBERTa teacher, int8_ffn_f32 (repostal-large; 5,000 rows)** | 97.94 / 97.18 | 79.86 / 75.76 | 94.34 | 84.19 / 85.77 | 78.2 (198.0) | 524 |
| mmBERT-6 distilled | 97.34 / 96.34 | 74.62 / 70.41 | 93.44 | 81.66 / 83.93 | 8.3 (19.5) | 113 |
| MiniLM-12 | 97.27 / 96.31 | 75.51 / 71.38 | 93.35 | 81.03 / 83.10 | 13.0 (29.6) | 93 |
| mmBERT-small distilled (22 layers) | 97.10 / 96.20 | 78.14 / 74.31 | 93.17 | 80.38 / 82.80 | 27.7 (64.4) | 144 |

**Test-set caveats.**

- Checkpoints were chosen on the first 2,000 rows of the clean test set, so the clean scores
  include rows used for selection.
- About 0.7 % of the clean rows that have a road, house number and postcode share all three
  (and the country) with a training line written another way.

**Float models.** PyTorch predictions on the full test sets with the shared scorer (`python -m
repostal_training.eval.predict`). Speed and size here are for the ONNX Runtime int8 dynamic-quantised export, timed as
a whole parse including tokenising: one thread, batch 1, 2,000 clean rows on the same VM
(`python -m repostal_training.export`). "Pruned" is the measured int8 model with the vocabulary pruned
(`training/repostal_training/prune.py`, below). The two 6-layer rows are float scores on the first 20,000 rows of
clean, noisy3 and fresh (real in full) and timed through the package; on that measure MiniLM-12
takes 13.0 ms against 13.3 here.

| model | lines | clean 4f | noisy3 4f | fresh 4f | real strict / lenient | clean full | noisy3 full | int8 ms median (p99) | int8 MB (pruned) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| libpostal default | | 89.77 | 49.47 | 78.57 | 72.68 / 73.62 | 86.93 | 37.61 | 0.18 | 1,873 (files) |
| libpostal Senzing | | 98.54 | 52.21 | 82.07 | 73.31 / 74.45 | 97.76 | 41.10 | 0.18 | 2,983 (files) |
| mDeBERTa-v3-base (teacher) | 10.0 M | **97.56** | **79.96** | 94.68 | **84.23 / 85.84** | **96.70** | **75.97** | 57.3 (101.1) | 338 |
| Multilingual-MiniLM-L12-H384 | 15.9 M | 97.28 | 75.28 | 93.53 | 81.17 / 83.28 | 96.34 | 71.35 | 13.3 (23.3) | 118 (83) |
| mmBERT-small | 5.9 M | 96.99 | 77.25 | 93.47 | 81.74 / 83.98 | 96.01 | 73.08 | 26.9 (45.9) | 142 (118) |
| mmBERT-small, distilled from the teacher | +5.1 M | 97.20 | 78.84 | 93.58 | 81.48 / 83.74 | 96.22 | 75.14 | 27.3 (63.1) | 142 (118) |
| MiniLM, first 6 layers, distilled from the teacher | +15.0 M | 97.33 | 75.07 | 93.42 | 82.01 / 83.89 | 96.42 | 71.17 | 6.7 (16.1) | 107 (72) |
| mmBERT-small, first 6 layers, distilled from the teacher | +15.0 M | 97.32 | 75.12 | 93.44 | 81.59 / 83.80 | 96.34 | 70.93 | 8.3 (19.5) | 110 (86) |
| window, retired fast tier, mix b | 150 M | 97.30 | 60.35 | 96.91 | 80.25 / 81.53 | 96.13 | 53.73 | 0.015 | 76 |
| conv, retired fast tier, mix b | 150 M | 97.08 | 60.18 | 96.80 | 81.81 / 83.44 | 95.80 | 53.88 | 0.012 | 76 |

**Columns.** "4f" is the four-field score (strict; the ward-lenient value differs by at most
0.1). The licences are MIT for all three pretrained encoders.

**Agreement of int8 with PyTorch**, on word labels: teacher 98.3 %, MiniLM 99.9 %,
mmBERT 99.8 %.

**How each model was trained:**

| model | lines per step | other settings |
|---|---|---|
| teacher | 128 | bf16 |
| MiniLM, mmBERT | 256 | |
| distilled model | | starts from mmBERT's best weights; soft labels at alpha 0.5, temperature 2; mmBERT won the choice on clean validation |
| 6-layer students | 256 | the first 6 encoder layers of MiniLM's best weights, or of the distilled mmBERT; distilled from the teacher at lr 1e-4 for 58.6 k steps (`std_*6_distil.yaml`). MiniLM-6 was still rising at the end (+0.34 clean validation full parse over the last fifth) and was not extended because the instance was gone; its last checkpoint (not published) can continue it with `--resume last` |

**Retired fast tier.** Window and conv are the hashed-feature taggers of the first design
(hashed word, affix and shape features with a window MLP or dilated convolutions and a CRF, run
by a hand-written Rust kernel); their speed is in ms on that kernel. That code was removed before
the first release and is not in this repository (`docs/history.md`). A third retired student, `attn_m` (a
4-layer, 256-wide transformer on hashed embeddings, 60 M lines), reached 97.1 clean and 62.3
noisy3 full parse on the 20,000-row monitor and 2.4 ms in ONNX f32. Its 268 MB f32 table did
not shrink under dynamic quantisation.


### int8 variants and pruning

Every number here comes from the `repostal` package on a bundle (`python -m repostal_training.score_bundle`):
one address per ONNX Runtime run, one thread, on the same VM. ORT's dynamic int8 sets activation
scales over the whole padded batch, so batched int8 scores and timings are not what a user gets.
The vocabulary is pruned (`training/repostal_training/prune.py`). Every bundle's encoding check matched 100 %.

Variants, first 5,000 rows of clean and noisy3, real in full:

| model | variant | clean 4f | noisy3 4f | real lenient | ms median | bundle MB |
|---|---|---:|---:|---:|---:|---:|
| MiniLM-6 distilled | f32 | 97.66 | 75.14 | 83.89 | 9.8 | 296 |
| MiniLM-6 distilled | int8 | 97.50 | 75.18 | 83.79 | 6.6 | 82 |
| MiniLM-6 distilled | int8_ffn_f32 | 97.62 | 75.02 | 83.88 | 9.6 | 103 |
| mmBERT-6 distilled | f32 | 97.54 | 74.46 | 83.80 | 13.5 | 370 |
| mmBERT-6 distilled | int8 | 97.56 | 73.94 | 83.93 | 8.8 | 113 |
| mmBERT-6 distilled | int8_ffn_f32 | 97.50 | 74.30 | 83.92 | 12.1 | 137 |
| MiniLM-12 | f32 | 97.78 | 75.00 | 83.28 | 19.7 | 338 |
| MiniLM-12 | int8 | 97.68 | 75.46 | 83.10 | 12.7 | 93 |
| MiniLM-12 | int8_ffn_f32 | 97.78 | 74.86 | 83.23 | 17.8 | 136 |
| mmBERT-small distilled | f32 | 97.42 | 78.88 | 83.74 | 45.5 | 493 |
| mmBERT-small distilled | int8 | 97.30 | 78.00 | 82.80 | 29.2 | 144 |
| mmBERT-small distilled | int8_ffn_f32 | 97.36 | 78.88 | 83.46 | 41.2 | 232 |

int8 costs at most about 0.2 points on clean and 0.9 on noisy3 against f32. Keeping the
feed-forward layers in f32 wins back noisy3 on the 22-layer mmBERT but costs speed and size, so
int8 is the variant to ship.

**Pruning.** `training/repostal_training/prune.py` keeps the pieces seen when encoding the published training
sample and the generated shards (places lines included), noised as in training, plus every
special, single-character and byte-fallback piece and the 60,000 most likely pieces. Pieces seen
in training alone were not enough: MiniLM then agreed with the unpruned model on 99.66 % of rows,
and on 87 % of Thai rows. As shipped, pruned and unpruned predictions agree on 99.98 % (MiniLM)
and 99.99 % (mmBERT) of 1.44 M test rows, and set scores move by at most 0.01 points. The weakest
scripts are Devanagari and the other Indic scripts on MiniLM's tokenizer (97.8 to 98.8 %
agreement). MiniLM keeps 157 k of 250 k pieces (int8 118 to 83 MB); mmBERT keeps 193 k of 256 k
(142 to 118 MB).

**Real addresses: the worst countries** (lenient), against the better libpostal model in each
country:

| model | worst countries |
|---|---|
| teacher | JP −1.1, DE −0.5 |
| MiniLM | JP −11.1, PL −6.3, IN −3.1 |
| mmBERT | JP −11.7, PL −4.5 |
| distilled | JP −13.4, PL −2.3, SA −2.2 |
| window | JP −33.0, TW −17.7, KR −8.2 |
| conv | JP −23.3, KR −4.5 |

**Real addresses per country**, strict / lenient, 1,500 strings each. The shipped models are int8
through the package; the teacher is its float model.

| country | libpostal default | libpostal Senzing | teacher (float) | MiniLM-6 distilled | mmBERT-6 distilled | MiniLM-12 | mmBERT-small distilled-22 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AU | 65.33 / 65.33 | 99.73 / 99.73 | 99.60 / 99.60 | 99.73 / 99.73 | 99.20 / 99.20 | 99.73 / 99.73 | 99.47 / 99.47 |
| BR | 99.20 / 99.20 | 74.67 / 74.67 | 99.53 / 99.53 | 99.73 / 99.73 | 99.67 / 99.67 | 99.53 / 99.53 | 99.53 / 99.53 |
| DE | 100.00 / 100.00 | 100.00 / 100.00 | 99.47 / 99.47 | 99.73 / 99.73 | 99.33 / 99.33 | 99.07 / 99.07 | 99.87 / 99.87 |
| ES | 57.87 / 57.87 | 58.40 / 58.40 | 70.07 / 70.07 | 70.47 / 70.47 | 68.93 / 68.93 | 66.00 / 66.00 | 70.73 / 70.73 |
| FR | 93.73 / 93.73 | 93.73 / 93.73 | 94.00 / 94.00 | 93.73 / 93.73 | 93.93 / 93.93 | 93.93 / 93.93 | 93.87 / 93.87 |
| GB | 62.40 / 62.67 | 63.73 / 63.73 | 68.33 / 68.33 | 66.47 / 66.47 | 66.80 / 66.80 | 65.93 / 65.93 | 65.13 / 65.13 |
| ID | 69.73 / 69.73 | 82.53 / 82.53 | 97.27 / 97.27 | 96.40 / 96.40 | 96.87 / 96.87 | 95.40 / 95.40 | 96.20 / 96.20 |
| IN | 91.20 / 91.20 | 87.33 / 87.33 | 95.40 / 95.40 | 92.67 / 92.67 | 93.07 / 93.07 | 89.00 / 89.00 | 90.33 / 90.33 |
| IT | 60.93 / 60.93 | 68.27 / 68.27 | 68.33 / 68.33 | 67.00 / 67.00 | 67.60 / 67.60 | 67.53 / 67.53 | 67.53 / 67.53 |
| **JP** | 71.60 / 78.93 | 57.47 / 68.80 | 49.00 / 77.87 | 24.87 / 59.93 | 23.73 / 64.13 | 27.47 / 66.60 | 23.93 / 69.00 |
| KR | 53.73 / 54.13 | 46.93 / 56.00 | 92.13 / 92.53 | 85.40 / 85.40 | 86.80 / 87.07 | 88.67 / 88.67 | 88.53 / 88.93 |
| MX | 58.00 / 58.00 | 84.13 / 84.13 | 91.27 / 91.53 | 89.13 / 89.40 | 89.53 / 91.60 | 89.33 / 89.40 | 87.53 / 87.93 |
| NL | 44.13 / 44.13 | 39.73 / 39.73 | 49.60 / 49.60 | 46.33 / 46.33 | 40.53 / 40.53 | 45.47 / 45.47 | 47.00 / 47.00 |
| **PL** | 92.93 / 92.93 | 81.07 / 81.07 | 94.00 / 94.00 | 92.93 / 92.93 | 93.27 / 93.27 | 84.40 / 84.40 | 79.00 / 79.00 |
| RU | 97.87 / 97.87 | 97.87 / 97.87 | 99.33 / 99.33 | 98.67 / 98.67 | 99.00 / 99.00 | 98.80 / 98.80 | 98.87 / 98.87 |
| SA | 77.73 / 77.73 | 89.73 / 89.73 | 90.33 / 90.33 | 89.60 / 89.60 | 88.60 / 88.60 | 89.93 / 89.93 | 87.67 / 87.67 |
| TR | 65.73 / 74.00 | 76.40 / 76.40 | 87.67 / 87.80 | 94.20 / 94.20 | 87.60 / 87.60 | 95.53 / 95.53 | 88.00 / 88.00 |
| TW | 92.53 / 92.67 | 68.27 / 68.27 | 96.87 / 97.20 | 96.93 / 97.27 | 97.00 / 97.33 | 97.73 / 97.93 | 96.40 / 96.53 |
| US | 96.53 / 98.93 | 92.67 / 94.93 | 97.60 / 99.87 | 97.53 / 99.93 | 97.60 / 100.00 | 97.40 / 99.53 | 97.27 / 99.67 |
| ZA | 2.40 / 2.40 | 3.60 / 3.60 | 44.80 / 44.80 | 36.20 / 36.20 | 44.13 / 44.13 | 29.67 / 29.67 | 30.73 / 30.73 |

**Japan is the weak country for every small model.** The default MiniLM-6 scores
59.93 lenient on Japanese addresses against libpostal's 78.93; the teacher has no such gap.
MiniLM-6 is also 6.7 points under MiniLM-12 on Japan, its largest loss from the cut. Poland is a gap
for MiniLM-12 and the 22-layer mmBERT (84.40 and 79.00 lenient against 92.93), not for the 6-layer models.

**Per training source, four-field.** The first two columns come from the clean set and the rest
from fresh.

| model | Senzing | 2017 | generated addresses | generated places | GeoNames short forms |
|---|---:|---:|---:|---:|---:|
| libpostal default | 88.91 | 99.19 | 86.71 | 72.32 | 64.67 |
| libpostal Senzing | 99.37 | 89.22 | 89.53 | 76.73 | 67.99 |
| teacher | 97.79 | 95.01 | 99.25 | 89.07 | 94.05 |
| MiniLM | 97.52 | 94.51 | 99.19 | 86.42 | 93.33 |
| mmBERT | 97.26 | 93.95 | 99.07 | 86.14 | 94.22 |
| distilled | 97.45 | 94.44 | 99.05 | 86.53 | 93.97 |
| window (mix b) | 97.48 | 95.38 | 97.58 | 96.91 | 93.99 |

**Findings:**

- **Pretraining is what handles messy input.** On noisy3 the pretrained taggers reach 75 to 80
  four-field. The from-scratch window and conv models reach 60, and libpostal 49 to 52.
- **Clean lines are close for every model**, at 97.0 to 97.6 four-field. libpostal's Senzing
  model scores 98.5, but it was trained on the files that supply 92 % of the clean lines. The
  2017 source shows the label-convention gap: the published models trail the 2017 model there
  (95 against 99).
- **Real addresses:** all the standard models beat both libpostal models overall, by 9 to 11
  points lenient.
  - Japanese is the weak country for the small models (11 to 13 points under libpostal). The
    teacher has no such gap, so a distillation that targets JP, or more JP data, is the next
    lever.
- **Generated places lines** score about 86 for the standard models. Mix e left the places
  lines out (they cost noisy3 in the mix comparison). Their convention needs work before they
  are used.
- **Distillation** added 1.6 points on noisy3 four-field and 0.2 on clean, and cost nothing
  in speed.
- **Six layers are enough for MiniLM.** Distilled into its first 6 layers, MiniLM matches the
  12-layer model through the package (clean 97.20 against 97.27, noisy3 75.21 against
  75.51, real lenient 83.79 against 83.10) at half the time. mmBERT does not keep its
  noisy3 lead when cut to 6 of its 22 layers: 74.62 against 78.14 for the full depth.
- **The custom-loop teacher** stalled at 29 % token accuracy. transformers 5 loads mDeBERTa's
  weights as float16, and the standard stack learned once the weights were loaded as float32.
  That is the likely cause, but it was not verified on the old code.
- **Scorer fix.** The real-address score now merges a part's words into one slice of
  the text. Before the fix, CJK cities were space-joined ideographs and scored wrong: JP and
  TW near 0 for the standard models. The rows above are after the fix.

**Recommendation (decided).** The default model is **MiniLM-6 distilled, int8, pruned**:

- 6.7 ms median per address on one core and an 82 MB bundle, inside the 2 to 10 ms target;
- equal to the 12-layer MiniLM on every set through the package (clean 97.20 against
  97.27, noisy3 75.21 against 75.51, fresh 93.38 against 93.35, real lenient
  83.79 against 83.10) at half the time;
- about 9 points over the better libpostal model on real addresses, Japan aside.

It was still rising at the end of its run (+0.34 clean validation full parse over the last
fifth); its last checkpoint (not published) can continue it with `--resume last`. The
teacher ships as the optional large model. Model weights are released under CC-BY-4.0.

mmBERT-6 is the close alternative: 0.1 to 0.2 points better on clean, fresh and real, 0.6 worse
on noisy3, slower and larger. The 22-layer distilled mmBERT keeps about 3 more noisy3 points at
28 ms. Do not ship a fast tier: window and conv lose about 15 points on noisy3 and up to 33 on
Japanese real addresses.

**Next training round:**

- a separate validation split, so that checkpoint selection no longer uses clean test rows;
- continue MiniLM-6 from its last checkpoint;
- Japanese: more JP data, or a distillation that targets JP;
- fix the places-line generator before using those lines.

**Not met from the original success bar:**

- clean within 0.5 points of Senzing on Senzing lines (97.5 against 99.4 four-field, on lines
  Senzing trained on);
- under 30 µs and under 40 MB, later relaxed to a few milliseconds and about 100 MB.

## Generated places lines

Generated Overture places lines cost about 3 points of noisy3 full parse in the data-mix
comparison, at both weights (b2 and d against c2 and e). The standard models trained
without them score about 86 four-field on the fresh set's `gen-places` rows, against about
99 on `gen-addresses`. The likely cause is the label convention for venue and locality
names, not model capacity: the largest disagreements between the gold and `std_minilm`
are `house` against `road` (26 k tokens), `road` against `city`, `house` against `city`
and `house` against `suburb`. Many lines are a name plus a city with no street, so the
same word is `house` in one line and `road` or `suburb` in another, and some source
names are noisy. Typical rows (gold / predicted):

- `Amsteldiep, Lelystad, Lelystad, The Netherlands`: Amsteldiep house / road; the first
  Lelystad house / city.
- `Квартал «Прибрежный» Сочи Krasnodar Krai RU`: the quarter name house / suburb.
- `Touba Ca Kanam, Touba, Sénégal`: Touba Ca Kanam house / road.

This was not investigated further. The generator's convention should be fixed before any
scale-up.

## libpostal (baselines)

| model | clean four-field | noisy3 four-field | real | clean full parse | noisy3 full parse |
|---|---:|---:|---:|---:|---:|
| libpostal default | 89.77 / 89.77 | 49.47 / 49.47 | 72.68 / 73.62 | 86.93 | 37.61 |
| libpostal senzing | 98.54 / 98.54 | 52.21 / 52.22 | 73.31 / 74.45 | 97.76 | 41.10 |

Caveats: libpostal's Senzing model was trained on Senzing's files, which supply 92 % of
the clean held-out lines, so most of its clean score is on data it has seen; the default
model follows the older 2017 label convention and is marked wrong where Senzing
relabelled. On fresh (four-field): default 78.57, Senzing 82.07.

## Data-mix comparison (chose the mix of the standard runs)

One small model per mix (the retired window tagger, 2^21-row table, 30 M lines each,
same seed), so only the differences between rows mean anything. Published: Senzing 0.6
+ 2017 relabelled 0.15. Generated: the filtered generator output (`gen`, or `noplaces`
without Overture places lines) at the weight shown.

| mix | generated | clean full parse | noisy2 | noisy3 (20k) | fresh (20k) | real strict / lenient |
|---|---|---:|---:|---:|---:|---:|
| a | none | 95.48 | 92.19 | 58.81 | 73.96 | 77.67 / 79.40 |
| b2 | gen 0.25 | 94.66 | 91.19 | 55.57 | 92.39 | 81.20 / 82.56 |
| c2 | noplaces 0.25 | 95.05 | 91.40 | 58.24 | 84.34 | 78.76 / 80.48 |
| d | gen 0.1 | 95.20 | 91.80 | 56.07 | 91.07 | 79.83 / 81.51 |
| e | noplaces 0.1 | 95.32 | 91.91 | 58.78 | 84.34 | 78.40 / 80.81 |

Mix e (chosen for the standard runs) on the full sets with the shared scorer:
four-field clean 96.65, noisy3 64.62 / 64.62, fresh 90.79 / 90.83; full parse clean
95.32, noisy3 58.70, fresh 84.55; real 78.40 / 80.81. By source (four-field / full
parse): Senzing 96.88 / 95.55, 2017 94.06 / 92.75, generated addresses 97.38 / 96.60,
generated places 81.77 / 66.76, GeoNames short forms 93.08 / 93.08.

Caveats: noisy3 and fresh in the table are the training-time monitor on their first
20,000 rows. fresh includes generated places lines, so the mixes with places (b2, d)
are partly in-distribution there; their lead on real addresses may come from the same
overlap of place names (the generated data excludes the real-address records and their
H3 cells, but not other places in them). Places lines cost noisy3 and clean accuracy. The comparison used the window model only (one
small model per mix, 30 M lines, one seed). At 20,000 rows the standard error is about 0.15
points on clean and 0.35 on noisy3, so differences near 0.3 are within noise. The standard
models then used mix e.
