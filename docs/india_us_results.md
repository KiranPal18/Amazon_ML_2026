# Amazon ML Challenge: Entity Resolution Results Report

**Workspace:** repository root  
**Report prepared:** 2026-09-28  
**Scope:** Pipeline design, saved validation results, test prediction outputs, runtime observations, and remaining considerations.

## Executive summary

The current solution combines lexical and semantic retrieval to generate likely
entity matches, then scores candidate pairs with an XGBoost classifier trained
on the RTX 4060. It uses the frozen `intfloat/multilingual-e5-base` encoder for
768-dimensional semantic embeddings, a deterministic sample of target records
for dense retrieval, and full-corpus lexical retrieval. The pipeline tunes its
decision threshold on a held-out validation subset using the challenge's
row-wise macro F0.5 metric.

The recorded E5-base validation macro F0.5 is **0.88942**. The preceding E5-small
run recorded **0.89043** on the same reported fit and validation sample sizes.
Thus E5-base did not improve the measured validation score; its score is lower
by about **0.00100**. E5-base did increase candidate recall after rank fusion,
from lexical-only **86.18%** to **88.14%**, but this retrieval gain did not
translate into a higher final validation F0.5.

The latest recorded test artifacts contain completed country results for the
US, France, and India. The two submission TSVs each contain 1,732,545 lines,
including a header, corresponding to 1,732,544 Source 1 test records. The user
reported that India prediction was substantially slower (about 30 rows/second)
than the US and France (about 80–100 rows/second). A country-only prediction
option was added so one country can be regenerated while compatible completed
country outputs are reused.

## Pipeline implemented

### 1. Record preparation and lexical retrieval

The pipeline uses the existing normalized record serialization and hashed
character/word lexical representation. FAISS indexes support retrieval over
combined name/address, name-only, and address-only signals, with exact-name
blocks as an additional route. These indexes cover the full target tables and
remain available for records not selected into the dense target bank.

### 2. Semantic retrieval

The dense encoder is the frozen `intfloat/multilingual-e5-base` model, pinned
to a specific Hugging Face revision. It produces normalized 768-dimensional
vectors using E5's `query:` and `passage:` prefixes. The target bank uses a
deterministic 25% sample to control storage and indexing cost; Source 1 queries
are encoded at a 100% rate. FAISS finds semantic neighbors within country and
source partitions.

### 3. Candidate fusion and pair scoring

Lexical and semantic candidate routes are combined through reciprocal-rank
fusion. The pipeline keeps at most 48 candidates per target source. The
candidate pairs are described by lexical, semantic, name, address, numeric
agreement/conflict, rank, and missing-field features. A CUDA XGBoost binary
classifier scores the pairs. During fitting, known positive pairs are injected
only into fitting rows; validation and test rows do not receive this injection.

### 4. Validation and threshold selection

The saved E5-base run used 50,000 Source 1 rows for fitting and 10,000 separate
rows for validation. A global prediction threshold was selected to maximize
row-wise macro F0.5 over the held-out validation set. The selected E5-base
threshold was **0.62**. The saved model reached iteration **599** of the
configured 600 rounds. Validation checkpoints were recorded every 50 rounds.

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

The retrieval change added approximately **1.96 percentage points** of
candidate recall over the lexical route. The end-to-end validation score was
nevertheless marginally lower than E5-small. A larger embedding dimension alone
does not guarantee a better classifier score.

The earlier score of **0.755** was reported by the user for a previous
approach. It should not be treated as directly comparable to these saved
validation metrics unless it was measured on the same split and with the same
metric implementation.

## Test predictions and files

The latest inspected query manifest listed these Source 1 country partitions:

| Country | Source 1 test rows | Prediction result |
|---|---:|---|
| US | 663,106 | Complete |
| France | 259,452 | Complete |
| India | 809,986 | Complete |
| **Total** | **1,732,544** | **Complete** |

The generated files are:

- `output/matching_results.tsv` — predictions submitted as entity matches.
- `output/candidate_pairs.tsv` — candidate IDs considered by the classifier.

At the latest artifact inspection, both files had 1,732,545 lines: one header
plus one row per Source 1 test entity. This is a row-count check; it does not by
itself establish that a separate submission validator was run after the final
country-only prediction.

## Inference performance and country-only reruns

The user observed roughly 80–100 rows/second for the US and France, and about
30 rows/second for India. India has 809,986 query rows, about 1.22 times the US
count, so query count alone does not explain the lower rate. Country-specific
target-bank size, record length, and retrieval/feature work can also affect
throughput. The run did not include per-stage timing sufficient to identify
which operation dominates India's runtime.

The CLI now supports `predict --country India`. It recomputes the selected
country and reuses compatible completed outputs for the other countries when
their model, report, query partition, E5 banks, and retrieval settings match.
For the RTX 4060, the suggested larger-batch command is:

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

The larger batch settings can improve throughput but do not guarantee a speedup.
If overall inference runs out of memory, reduce `--inference-batch-size` to
1024. The E5 encoder reduces its internal batch after a CUDA out-of-memory
event. A country prediction is written atomically after that whole country
finishes; an interrupted partial country file is not resumed from its last row.

## LightGBM consideration

The current pair checkpoint is an XGBoost model. It cannot be loaded directly as
a LightGBM model: XGBoost documents its own model I/O format, while LightGBM
loads and saves its own Booster format ([XGBoost model I/O](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html),
[LightGBM Booster API](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.Booster.html)).
Keeping the E5 encoder, target banks, and candidate-generation artifacts while
switching classifiers is possible, but requires training a new LightGBM pair
classifier and retuning the validation threshold. For a
consistent submission, all country predictions would then need to be generated
with that classifier and threshold; combining old XGBoost country outputs with
new LightGBM output for India would mix models.

Changing classifiers also may not resolve India's end-to-end runtime. The
current run does not measure E5 encoding, FAISS search, feature calculation,
and classifier scoring separately. LightGBM could only accelerate the scoring
share, not automatically the entire retrieval and feature-generation path.
The present completed XGBoost predictions should be retained unless a separate
LightGBM validation experiment shows a worthwhile score or speed benefit.

## Current status and practical next steps

1. The E5-base model, FAISS banks, XGBoost pair model, validation report, and
   three country prediction results are present in the workspace.
2. The submission TSVs cover the full recorded test row count.
3. The E5-base validation score is marginally below E5-small, despite higher
   fused candidate recall.
4. Run the challenge's official submission validator against both output files
   if it has not already been run after the last prediction update.
5. Do not replace the classifier only for India. If testing LightGBM, use the
   same held-out split and candidate-generation settings, compare validation
   macro F0.5, then regenerate every country only if the new classifier is
   selected.

## Artifact references

- E5-base validation metrics: `artifacts/entity_resolution_e5_base/training_report.json`.
- E5-small validation metrics: `artifacts/entity_resolution_e5/training_report.json`.
- Pipeline guide: `code/india_us/README.md`.
- Prediction implementation: `code/india_us/src/er/hybrid_predict.py`.
