# Inference speed fix and checkpoint compatibility

## Observed problem

The saved France run was taking roughly 87 seconds per 128 references. When we
checked, 228 completed batches covering 29,184 France references were saved,
through `part-000227`, and the Python inference process had stopped.

A bounded profile of 16 later France references spent 14.19 seconds in ranked
FTS searches and 3.12 seconds in document-frequency calls. The timings are nested,
so they shouldn't be added together. We did not refit the model.

## Root cause and changes

The index is contentless FTS5 with `detail=none`. It stores no phrase instances,
so its BM25 scores are all zero. The old `ORDER BY rank` still did expensive
phrase-frequency work and then returned rows in row-ID tie order anyway. The new
path selects that row-ID order directly, and only for this index schema. Other
index schemas keep the original rank query. This matches SQLite's
[documented contentless detail-mode limitations](https://www.sqlite.org/fts5.html#the_detail_option).

Candidate behavior is unchanged. Switching to real BM25 ranking would be a
separate modeling change that needs its own validation and prediction run. The
model stays selected at calibration macro F0.5 0.892051 and audit macro F0.5
0.899172; we didn't recompute those scores or use them to tune the speed change.

Other changes:

- Cache exact token document frequencies in a separate 45.3 MiB SQLite file.
  All 2,648,362 values are copied from the existing FTS vocabulary, with no
  approximations, altered IDF definitions or record pruning.
- Fetch uncached target records in batches, and reuse each candidate's heuristic
  score within its reference's retrieval pass.
- Cache calculated IDF values without changing their formula.
- Reuse the saved batch size automatically, and check that a completed batch's
  shards exist before skipping it. New checkpoints record shard sizes.
- Show completed batches, throughput and per-country ETA. Old checkpoint formats
  still load, and compatible resumes don't overwrite existing prediction manifests.

## Verification and measurements

- 24 reference records, eight each from France, India and US: candidate IDs, route
  ranks and all classifier input features after float32 conversion were identical
  to the original implementation.
- Existing France checkpoint `part-000227`, all 128 references: candidate TSV,
  matching TSV and probability-score TSV were **byte-for-byte identical**.
- Its stored original duration was **103.578752 s**, and the optimized run took
  **10.089224 s**, about **10.27× faster**. This is a single batch, and timing
  depends on OS cache and memory state.
- We hashed all **912 existing checkpoint files** before and after; none changed.
  Verification output went to a separate `artifacts/performance_check/` directory
  that is not part of the submission.
- Regression tests cover zero-rank query equivalence, exact frequency-cache values,
  old checkpoint acceptance and retrying a checkpoint whose shard is missing.

Raw measurements are in `reports/performance/verification.json`, `before.json`
and `after_query.json`. `src.profile_speed` does bounded read-only profiling.
`src.verify_speed` runs the preserved old code in `artifacts/performance_baseline/`
and checks existing output without modifying it. Both are development tools and
aren't needed for submission inference.

## Resume

From the project folder:

```powershell
.\.venv\Scripts\python.exe -u -m src.predict --workers 1
```

The saved batch size is 128. On startup the run should log 228/2,027 completed
France batches and continue from part 228. No index rebuild, retraining or
checkpoint deletion is needed. The wrapper's Predict stage also reuses the
existing index and the new frequency cache.

At the benchmark rate, the rest of France would take roughly five hours, and all
remaining countries one to two days with one worker. These are rough
extrapolations. The live ETA after a few batches is a better guide, especially
since India and US records look different from France.
