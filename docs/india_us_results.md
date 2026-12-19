# India/US results: E5 hybrid retrieval + XGBoost

This is our write-up of the pipeline in `code/india_us`, which produced the
India and US rows of our final Amazon ML Challenge submission.

## Summary

The pipeline combines lexical and semantic retrieval to find likely entity
matches, then scores candidate pairs with an XGBoost classifier we trained on
our RTX 4060. Dense retrieval uses the frozen `intfloat/multilingual-e5-base`
encoder (768 dimensions) over a deterministic sample of target records, and
lexical retrieval covers the full corpus. We tune the decision threshold on a
held-out validation subset with the challenge's row-wise macro F0.5.

E5-base reached a validation macro F0.5 of **0.88942**. Our earlier E5-small run
reached **0.89043** on the same fit and validation sample sizes, so E5-base came
out about **0.00100** lower. It did raise candidate recall after rank fusion,
from **86.18%** (lexical only) to **88.14%**, but that retrieval gain did not
carry through to final validation F0.5.

Our latest test artifacts contain completed results for the US, France, and
India. Each submission TSV has 1,732,545 lines: a header plus one row for each
of the 1,732,544 Source 1 test records. India prediction ran much slower than
the others (about 30 rows/second, against about 80–100 for the US and France),
so we added a country-only prediction option. It regenerates one country and
reuses the compatible finished outputs for the rest.

## Pipeline

### 1. Record preparation and lexical retrieval

We reuse our normalized record serialization and hashed character/word lexical
representation. FAISS indexes cover combined name/address, name-only, and
address-only retrieval, and exact-name blocks add one more route. These indexes
cover the full target tables, so records left out of the dense bank can still
be found.

### 2. Semantic retrieval

The dense encoder is the frozen `intfloat/multilingual-e5-base` model, pinned
to a specific Hugging Face revision. It produces normalized 768-dimensional
vectors using E5's `query:` and `passage:` prefixes. The target bank holds a
deterministic 25% sample to keep storage and indexing cheap, while Source 1
queries are encoded at a 100% rate. FAISS finds semantic neighbors within each
country and source partition.

### 3. Candidate fusion and pair scoring

We merge the lexical and semantic routes with reciprocal-rank fusion and keep at
most 48 candidates per target source. Each candidate pair gets lexical,
semantic, name, address, numeric agreement/conflict, rank, and missing-field
features, and a CUDA XGBoost binary classifier scores it. During fitting we
inject known positive pairs into the fitting rows only. Validation and test rows
never get this injection.

### 4. Validation and threshold selection

The saved E5-base run fit on 50,000 Source 1 rows and validated on 10,000
separate rows. We picked one global prediction threshold to maximize row-wise
macro F0.5 on the held-out set, which landed at **0.62**. The saved model
reached iteration **599** of the configured 600 rounds, with validation
checkpoints every 50 rounds.

## Validation results

| Metric | E5-small hybrid | E5-base hybrid |
|---|---:|---:|
| E5 embedding size | 384 | 768 |
| Fit rows | 50,000 | 50,000 |
| Validation rows | 10,000 | 10,000 |
| Selected threshold | 0.61 | 0.62 |
| Macro precision | 0.93695 | 0.93651 |
| Macro recall | 0.80100 | 0.79876 |
| **Macro F0.5** | **0.89043** | **0.88942** |
| Pair precision | 0.95870 | 0.95965 |
| Pair recall | 0.79680 | 0.79483 |

The E5-base report also records:

- **Lexical candidate recall:** 0.86179.
- **Combined candidate recall after the cap:** 0.88137.
- **Pair F0.5:** 0.92143.
- **XGBoost device:** `cuda:0`.
- **Validation positives:** 27,610 predicted true matches among 34,737 true matches.

E5 retrieval added about **1.96 percentage points** of candidate recall over the
lexical route, yet the end-to-end validation score was slightly lower than
E5-small. The bigger embedding alone did not give us a better classifier score.

An earlier approach of ours scored **0.755**. That number may not come from the
same split or metric implementation, so we don't compare it directly with the
results above.

## Test predictions and files

The latest query manifest we inspected listed these Source 1 country partitions:

| Country | Source 1 test rows | Prediction result |
|---|---:|---|
| US | 663,106 | Complete |
| France | 259,452 | Complete |
| India | 809,986 | Complete |
| **Total** | **1,732,544** | **Complete** |

The generated files are:

- `output/matching_results.tsv`: predicted entity matches for submission.
- `output/candidate_pairs.tsv`: candidate IDs the classifier considered.

At our last check, both files had 1,732,545 lines: one header plus one row per
Source 1 test entity.

## Inference speed and country-only reruns

We saw roughly 80–100 rows/second for the US and France and about 30
rows/second for India. India has 809,986 query rows, about 1.22 times the US
count, so query count alone doesn't explain the gap. Per-country target-bank
size, record length, and retrieval/feature work can also affect throughput. We
didn't log per-stage timings, so we can't say which step dominates India's
runtime.

The CLI supports `predict --country India`. It recomputes that country and
reuses the finished outputs for the other countries when their model, report,
query partition, E5 banks, and retrieval settings match. On the RTX 4060, the
larger-batch command is:

```bash
cd amazon_ml
source .venv/bin/activate
python code/india_us/run.py predict \
  --country India \
  --e5-batch-size 64 \
  --inference-batch-size 2048 \
  --e5-sample-rate 0.25 \
  --e5-query-rate 1.0 \
  --e5-top-k 24 \
  --max-candidates-per-source 48
```

Larger batches can speed things up but aren't guaranteed to. If overall
inference runs out of memory, drop `--inference-batch-size` to 1024. The E5
encoder shrinks its internal batch after a CUDA out-of-memory event. Each
country's predictions are written atomically once the whole country finishes,
so an interrupted country is not resumed from its last row.

## Why we stayed with XGBoost

We considered switching the pair classifier to LightGBM, mainly to speed up
India, and decided against it:

- The XGBoost checkpoint can't be loaded as a LightGBM model; each library has
  its own format ([XGBoost model I/O](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html),
  [LightGBM Booster API](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.Booster.html)).
  We could keep the E5 encoder, target banks, and candidate artifacts, but we
  would have to train a new classifier and retune the threshold.
- A consistent submission would then need every country regenerated with the
  new model and threshold. Swapping only India would mix two models.
- We never timed E5 encoding, FAISS search, feature calculation, and classifier
  scoring separately. LightGBM could only speed up the scoring part.

Without a LightGBM validation run showing a real score or speed gain, we kept
the completed XGBoost predictions.

## Outcome

The E5-base predictions covered all 1,732,544 test rows, and this three-country
submission scored about 0.95 on the public leaderboard. We later replaced the
France rows with output from a separate CatBoost model (see
`docs/EXPERIMENTS.md`), and the combined submission scored about 0.98. The India
and US rows in that final submission come from this pipeline.

## Artifact references

- E5-base validation metrics: `artifacts/entity_resolution_e5_base/training_report.json`.
- E5-small validation metrics: `artifacts/entity_resolution_e5/training_report.json`.
- Pipeline guide: `code/india_us/README.md`.
- Prediction implementation: `code/india_us/src/er/hybrid_predict.py`.
