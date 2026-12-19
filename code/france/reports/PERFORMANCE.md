# Inference speed fix and checkpoint compatibility

## Observed problem

The saved France run was taking roughly 87 seconds per 128 references in the
screenshot. At inspection, 228 completed batches covering 29,184 France references
were present, through `part-000227`. The Python inference process had stopped.

A bounded profile of 16 later France references measured 14.19 seconds in ranked
FTS searches and 3.12 seconds in document-frequency calls (timings are nested and
should not simply be added as independent components). Model fitting was not rerun.

## Root cause and changes

The index is contentless FTS5 with `detail=none`. It stores no phrase instances,
so its BM25 scores are all zero. The old `ORDER BY rank` still performed expensive
phrase-frequency work but returned the row-ID tie order. The new path selects that
same row-ID order directly, only for the matching index schema. Other index schemas
retain the original rank query. This behavior is consistent with SQLite's
[documented contentless detail-mode limitations](https://www.sqlite.org/fts5.html#the_detail_option).

This preserves the existing candidate behavior; it does not introduce a new
relevance ranking or claim to improve candidate recall. Introducing real BM25
ranking would be a separate modeling change requiring fresh validation and a
separate prediction run. The existing model remains selected at calibration
macro F0.5 0.892051 and audit macro F0.5 0.899172; those stored scores were not
recomputed or used to tune this performance change.

Further changes:

- Cache exact token document frequencies in a separate 45.3 MiB SQLite file.
  All 2,648,362 values are copied from the existing FTS vocabulary. No approximations,
  altered IDF definitions, or record pruning are introduced.
- Fetch uncached target records in batches and reuse each candidate's heuristic
  score within its reference's retrieval pass.
- Cache calculated IDF values without changing their formula.
- Automatically reuse the saved batch size; validate checkpoint shard presence
  before skipping a completed batch. New checkpoints record shard sizes.
- Show completed batches, throughput and per-country ETA. Preserve old checkpoint
  formats and do not overwrite existing prediction manifests on compatible resumes.

## Verification and measurements

- 24 reference records, eight each from France, India and US: candidate IDs, route
  ranks and all classifier input features after float32 conversion were identical
  to the original implementation.
- Existing France checkpoint `part-000227`, all 128 references: candidate TSV,
  matching TSV and probability-score TSV were **byte-for-byte identical**.
- Its stored original duration was **103.578752 s**; the checked optimized run was
  **10.089224 s**, approximately **10.27× faster**. OS cache and memory conditions
  can affect timing; this is one batch, not a full-run throughput guarantee.
- Hashes of all **912 existing checkpoint files** were checked before and after:
  no original checkpoint was changed. Verification output lives in a separate
  `artifacts/performance_check/` directory and is not part of the submission.
- Regression tests cover zero-rank query equivalence, exact frequency-cache values,
  old checkpoint acceptance and retrying a checkpoint whose shard is missing.

Raw measurements are in `reports/performance/verification.json`, `before.json`
and `after_query.json`. `src.profile_speed` supports bounded read-only profiling.
`src.verify_speed` uses the preserved old code in `artifacts/performance_baseline/`
and checks existing output without modifying it. These are development tools;
neither is needed for submission inference.

## Resume

From the project folder:

```powershell
.\.venv\Scripts\python.exe -u -m src.predict --workers 1
```

The saved batch size is 128. The run should log 228/2,027 completed France batches
at startup and start remaining work at part 228. No index rebuild, retraining, or
deletion of checkpoints is necessary. The wrapper's Predict stage also reuses
the existing index and new frequency cache safely.

The benchmark rate would put remaining France at roughly five hours and all
remaining countries on the order of one to two days with one worker. These are
rough extrapolations; use the new live ETA after several batches for a better
estimate, especially because India and US have different record patterns.
