# Business entity resolution: multilingual E5 + rank-fused retrieval

This pipeline produces the two required test TSV files for the Amazon ML
Challenge. Every Source 1 test record receives one output row. It can match zero,
one, or multiple Source 2 and Source 3 records.

The frozen retrieval model is [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base)
(MIT, 768 embedding dimensions). The pair classifier is XGBoost trained on CUDA. Training
uses labeled Source 1 rows and the supplied ground truth; no external business
lookup is used. The E5 encoder itself is not fine-tuned.

## Run the complete pipeline

From the workspace root:

```bash
cd amazon_ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r code/india_us/requirements.txt
python code/india_us/run.py doctor
python code/india_us/run.py all \
  --fit-rows 50000 --validation-rows 10000 \
  --e5-batch-size 32 --e5-sample-rate 0.25 --e5-query-rate 1.0 \
  --e5-top-k 24 --max-candidates-per-source 48 \
  --inference-batch-size 1024
```

The first E5-base run downloads the pinned model revision from Hugging Face into
`artifacts/entity_resolution_e5_base/model_cache`. A network connection is needed for
that initial download; later runs use the local cache. `doctor` confirms CUDA
and the required data files are visible before a long run.

The default labeled sample is 50,000 fitting Source 1 rows and 10,000 separate
validation rows, matching the completed E5-small run so the validation scores
can be compared on the same sample sizes. Most of the 2.2 million training
queries stay out of the expensive pair-feature/model-fitting stage. Increase
`--fit-rows` only if you have time and memory to spare; keep validation rows held out.

## Outputs and validation

- `output/matching_results.tsv`: leaderboard upload.
- `output/candidate_pairs.tsv`: exact pruned candidate set passed to the pair
  classifier at test time.
- `artifacts/entity_resolution_e5_base/training_report.json`: held-out candidate
  recall, tuned threshold, macro precision/recall/F0.5, pair-level metrics,
  per-round checkpoints, and CUDA device confirmation.

The challenge metric is per-Source-1 macro F0.5, including singleton rows. The
training stage chooses a threshold on the held-out validation rows and prints
precision, recall, and F0.5 checkpoints every 50 XGBoost rounds. `all` then
runs the supplied submission validator against both generated TSVs.

`matching_results.tsv` has columns `source1_entity_id` and
`matched_entity_ids`; `candidate_pairs.tsv` has columns `source1_entity_id` and
`candidate_entity_ids`. Both are tab-separated. Empty lists stay empty for
predicted singletons; ID lists have comma-separated S2-/S3- IDs.

## What the pipeline does

1. Normalize the source fields and preserve the existing fast character/word
   hash embeddings for exact and fuzzy lexical retrieval. The data is partitioned
   by country labels present in each split, so unseen test countries are handled.
2. Build candidate lists from the full lexical target indexes: combined name and
   address, name-only, address-only, and small exact normalized-name blocks.
3. Encode every selected Source 1 query with E5-base using its `query:` prefix. Search
   a deterministic 25% sample of each Source 2/3 country bank, whose records use
   the matching `passage:` prefix. E5 produces multilingual dense neighbors that
   complement character-level and address retrieval.
4. Combine the independent route ranks with reciprocal-rank fusion (RRF), then
   keep at most 48 candidates per source. The same cap and routes are used for
   fitting, validation, and test inference. This bounds pair scoring and output
   size while preserving candidates supported by more than one route.
5. Score each remaining pair with GPU XGBoost using embedding similarities,
   retrieval ranks, fuzzy name/address similarities, token overlap, address/name
   number agreement or conflict, and missing-field indicators. Fit-only gold
   injection supplies positive training examples; it is never used on validation
   or test rows.
6. Tune one global decision threshold on held-out per-entity macro F0.5, then
   write the required TSVs and validate their format and candidate consistency.

The 25% target bank stores normalized 768-dimensional vectors as FP16 and indexes
them with FAISS IVF-SQ8. The bank contains only a deterministic sample to control storage;
all targets remain available to the lexical route. The default E5 query rate is
100% for candidate recall. Lowering either rate changes the candidate
 distribution and requires rebuilding banks, retraining, and rerunning
 inference with the same settings.

## Separate stages and recovery

`all` is resumable for embedding banks and country prediction output. If a run is
interrupted, repeat the same `all` command. If training and test indexes are
already complete but prediction needs to restart, use:

```bash
cd amazon_ml
source .venv/bin/activate
python code/india_us/run.py predict \
  --e5-batch-size 32 --e5-sample-rate 0.25 --e5-query-rate 1.0 \
  --e5-top-k 24 --max-candidates-per-source 48 \
  --inference-batch-size 1024
```

For manual preparation, the supported stages are `embed`, `index`,
`address-index`, `bank`, `train`, and `predict`; use `--split train` for training
artifacts and `--split test` for test target indexes/banks. The run configuration
must match the saved training report at prediction time.

If CUDA memory is tight, lower `--e5-batch-size` (for example, 32) and
`--inference-batch-size` (for example, 512). The encoder also halves its active
batch size after a CUDA out-of-memory error. These are batching controls and do
not change the feature definitions. Keep retrieval rates, top-K values, and the
candidate cap consistent with training.

### Re-predict one country

If a country is slow after the other country predictions have finished, use
`predict --country COUNTRY` to recompute only that partition. Other completed
country results are checked against the model, report, query partition, E5
banks, and retrieval settings, then reused when the final submission files are
assembled. For the current India run on an 8 GB GPU, try:

```bash
python code/india_us/run.py predict \
  --country India --e5-batch-size 64 --inference-batch-size 2048 \
  --e5-sample-rate 0.25 --e5-query-rate 1.0 \
  --e5-top-k 24 --max-candidates-per-source 48
```

The larger batches may improve throughput, while the encoder automatically
halves its own batch size if it encounters CUDA out-of-memory. If the overall
inference batch causes a memory error, rerun with `--inference-batch-size 1024`.
Selecting a country recomputes that country from its first row; it does not
resume a partially written country file.

## Switching from E5-small to E5-base

E5-small outputs 384 dimensions; E5-base outputs 768. The larger encoder changes
dense similarities and candidate sets, so the prior E5-small banks and pair
checkpoint cannot be continued as-is. The `all` command reuses the existing
full-corpus lexical embeddings and indexes under `artifacts/entity_resolution_fast`,
builds fresh E5-base banks, retrains the pair classifier, then builds test banks
and produces predictions. E5-base artifacts stay separate under
`artifacts/entity_resolution_e5_base`. The new report compares its validation
macro F0.5 with the prior E5-small report when sample sizes match.

## Final package

The final challenge zip must contain both TSV files, this code folder, and the
completed `Documentation_template.md`. Enter your team details and the actual
validation result from `training_report.json` before packaging. The leaderboard
upload only needs `output/matching_results.tsv`.

```bash
zip -r TEAM_submission.zip \
  output/matching_results.tsv output/candidate_pairs.tsv \
  code/india_us Documentation_template.md \
  -x '*/__pycache__/*' '*.pyc'
```
