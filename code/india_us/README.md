# Business entity resolution: multilingual E5 + rank-fused retrieval

This is our pipeline for the Amazon ML Challenge entity resolution task. It
writes the two test TSV files the challenge asks for. Every Source 1 test record
gets one output row, which can match zero, one, or several Source 2 and Source 3
records. We first ran it on all three countries (about 0.95 on the public
leaderboard). France later got its own CatBoost model in `code/france`, and the
India/US rows of our final submission come from this pipeline.

For retrieval we use the frozen [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base)
encoder (MIT, 768 embedding dimensions). We do not fine-tune it. The pair
classifier is XGBoost trained on CUDA. Training uses labeled Source 1 rows and
the supplied ground truth, with no external business lookup.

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
`artifacts/entity_resolution_e5_base/model_cache`, so it needs a network
connection. Later runs use the local cache. `doctor` checks that CUDA and the
required data files are visible before you start a long run.

By default we fit on 50,000 labeled Source 1 rows and validate on 10,000
separate rows. These are the same sizes as our completed E5-small run, so the two
validation scores are directly comparable. Most of the 2.2 million training
queries never reach the expensive pair-feature and model-fitting stage. Raise
`--fit-rows` only if you have time and memory to spare, and keep the validation
rows held out.

## Outputs and validation

- `output/matching_results.tsv`: leaderboard upload.
- `output/candidate_pairs.tsv`: the exact pruned candidate set the pair
  classifier saw at test time.
- `artifacts/entity_resolution_e5_base/training_report.json`: held-out candidate
  recall, tuned threshold, macro precision/recall/F0.5, pair-level metrics,
  per-round checkpoints, and CUDA device confirmation.

The challenge metric is macro F0.5 per Source 1 row, singletons included. The
training stage picks a threshold on the held-out validation rows and prints
precision, recall, and F0.5 every 50 XGBoost rounds. `all` then runs the
supplied submission validator on both generated TSVs.

`matching_results.tsv` has columns `source1_entity_id` and
`matched_entity_ids`; `candidate_pairs.tsv` has columns `source1_entity_id` and
`candidate_entity_ids`. Both are tab-separated. Predicted singletons get an empty
list. Non-empty lists hold comma-separated S2-/S3- IDs.

## What the pipeline does

1. Normalize the source fields and reuse our fast character/word hash
   embeddings for exact and fuzzy lexical retrieval. We partition the data by
   the country labels present in each split, so test countries that never
   appear in training still work.
2. Build candidate lists from the full lexical target indexes: combined name and
   address, name-only, address-only, and small exact normalized-name blocks.
3. Encode every selected Source 1 query with E5-base using its `query:` prefix.
   Search a deterministic 25% sample of each Source 2/3 country bank, encoded
   with the matching `passage:` prefix. E5 adds multilingual dense neighbors on
   top of the character-level and address routes.
4. Merge the route rankings with reciprocal-rank fusion (RRF), then keep at most
   48 candidates per source. Fitting, validation, and test inference all use the
   same routes and cap. The cap bounds pair scoring and output size, and RRF
   favors candidates that more than one route found.
5. Score each remaining pair with GPU XGBoost. Features include embedding
   similarities, retrieval ranks, fuzzy name/address similarities, token
   overlap, address/name number agreement or conflict, and missing-field
   indicators. During fitting we inject gold matches to get positive examples.
   We never do this on validation or test rows.
6. Tune one global decision threshold on held-out per-entity macro F0.5, then
   write the TSVs and check their format and candidate consistency.

The 25% target bank stores normalized 768-dimensional vectors as FP16 in a
FAISS IVF-SQ8 index. We sample the bank only to save storage; the lexical route
still sees every target. The E5 query rate defaults to 100% for candidate
recall. Changing either rate changes the candidate distribution, so you then
have to rebuild the banks, retrain, and rerun inference with the same settings.

## Separate stages and recovery

`all` can resume embedding banks and per-country prediction output. If a run is
interrupted, repeat the same `all` command. If the training and test indexes are
done and only prediction needs to restart, run:

```bash
cd amazon_ml
source .venv/bin/activate
python code/india_us/run.py predict \
  --e5-batch-size 32 --e5-sample-rate 0.25 --e5-query-rate 1.0 \
  --e5-top-k 24 --max-candidates-per-source 48 \
  --inference-batch-size 1024
```

To run stages by hand, use `embed`, `index`, `address-index`, `bank`, `train`,
and `predict`. Pass `--split train` for training artifacts and `--split test` for
test target indexes and banks. At prediction time the run configuration must
match the saved training report.

If CUDA memory is tight, lower `--e5-batch-size` (for example, 32) and
`--inference-batch-size` (for example, 512). The encoder also halves its batch
size by itself after a CUDA out-of-memory error. These flags only control
batching and leave the features unchanged. Keep the retrieval rates, top-K
values, and candidate cap the same as in training.

### Re-predict one country

If one country is still slow after the others have finished, use
`predict --country COUNTRY` to recompute just that partition. The other finished
country results are checked against the model, report, query partition, E5
banks, and retrieval settings, then reused when the final submission files are
assembled. For India on an 8 GB GPU, try:

```bash
python code/india_us/run.py predict \
  --country India --e5-batch-size 64 --inference-batch-size 2048 \
  --e5-sample-rate 0.25 --e5-query-rate 1.0 \
  --e5-top-k 24 --max-candidates-per-source 48
```

Larger batches may speed things up, and the encoder halves its own batch size
if it hits CUDA out-of-memory. If the overall inference batch runs out of
memory, rerun with `--inference-batch-size 1024`. Selecting a country recomputes
it from its first row. A partially written country file is not resumed.

## Switching from E5-small to E5-base

E5-small outputs 384 dimensions and E5-base outputs 768. The larger encoder
changes dense similarities and candidate sets, so the old E5-small banks and
pair checkpoint can't be reused. `all` keeps the full-corpus lexical embeddings
and indexes under `artifacts/entity_resolution_fast`, builds fresh E5-base
banks, retrains the pair classifier, then builds test banks and predicts.
E5-base artifacts live separately under `artifacts/entity_resolution_e5_base`.
When sample sizes match, the new report compares its validation macro F0.5 with
the E5-small report.

## Final package

The final challenge zip holds both TSV files, this code folder, and the
completed `Documentation_template.md`. Fill in the team details and the
validation result from `training_report.json` before packaging. The leaderboard
upload only needs `output/matching_results.tsv`.

```bash
zip -r TEAM_submission.zip \
  output/matching_results.tsv output/candidate_pairs.tsv \
  code/india_us Documentation_template.md \
  -x '*/__pycache__/*' '*.pyc'
```
