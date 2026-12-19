# How the France output was combined

Our final submission routes each test Source 1 reference by country. France rows come from this repository's full-scoring lexical/address retrieval and CatBoost model. India and US rows come from our E5 embedding pipeline. The merge itself was done by `code/merge/finalize_submission.py`.

## Country split

We read each reference's country from `dataset/student_resource/dataset/test/test_source1.tsv`. Entity IDs stay as exact strings, including prefixes and leading zeros.

| Source 1 country | Method supplying the rows | Data rows |
|---|---|---:|
| France | Full-scoring CatBoost method in this repository | 259,452 |
| India | E5 embedding pipeline | 809,986 |
| US | E5 embedding pipeline | 663,106 |
| Total | Combined output | 1,732,544 |

Each final TSV has 1,732,545 lines including its single header. Because we routed by country, the two methods kept their own retrieval, scores and thresholds. Nothing was averaged or retrained for the merge.

## France settings

- Country-specific lexical/name/address retrieval, route limit 32, at most 64 final candidates per reference, and bridge retrieval depth 2.
- The original 95-feature `full` CatBoost ensemble: `full_42.cbm` and `full_2026.cbm`.
- Match threshold **0.67** and reference top-score gate **0.77**.
- Full scoring of every retained candidate. No deadline filter or weak-tail skipping for France.

The model was fitted on labeled US/India training data and applied to France, which has no labels. Its **0.899172 audit macro F0.5** is a local US/India holdout result, not a France or combined test score. We used this method only for France because time and local hardware were limited (RTX 3050 Laptop GPU with 4 GB VRAM and about 7.34 GiB usable RAM). The EDA, feature selection, heuristic results and ablations are in `README.md`, with supporting reports under `reports/` and `artifacts/model/`.

The France slice lives in:

```text
output/france_only_original/matching_results.tsv
output/france_only_original/candidate_pairs.tsv
output/france_only_original/provenance.json
```

Both TSVs have **259,452 data rows**. `provenance.json` records the model identity and the full-scoring policy. We exported it from existing checkpoints with:

```powershell
.\.venv\Scripts\python.exe -u -m src.export_country --country france --out output/france_only_original
if ($LASTEXITCODE -ne 0) { throw 'France export failed; keep the checkpoint files and inspect the error.' }
```

The exporter doesn't train or predict. It rejects batches marked as deadline-filtered and refuses to overwrite existing output or temporary files.

## The merge

`finalize_submission.py` streams the E5 pipeline's all-country matching and candidate files side by side and writes both outputs in the same row order. For each of the 259,452 France references it replaces the matching row with our France prediction from `output/france_comparison.tsv`, this pipeline's matching-only France output (the merge script calls it `inputs/france_heuristic_predictions.tsv`; the two files are byte-identical). India and US rows pass through unchanged. If a France match is missing from that reference's candidate list, the script appends it, so every match is still a subset of its candidates. `code/merge/merge_report.json` records 1,732,544 query rows, 259,452 France rows replaced and 31,396 France match IDs added to the candidate file.

## Output format

UTF-8 without a BOM, literal tab delimiters and LF line endings. The headers are:

```text
source1_entity_id	matched_entity_ids
```

```text
source1_entity_id	candidate_entity_ids
```

ID lists are comma-separated with no spaces or quoting. A no-match row is the Source 1 ID, a tab and an empty second field (never `NaN`, `None`, `[]` or a quoted empty string). The TSVs are keyed by Source 1, so Source 2/3 records without a match get no rows of their own.

## Validation checks

The merge script fails, and leaves no output, unless:

- both input files have the exact headers above;
- matching and candidate rows line up by Source 1 ID on every line;
- every Source 1 ID starts with `S1-` and appears exactly once;
- no ID list has empty or duplicate entries;
- there are exactly 1,732,544 rows and all 259,452 France IDs were found;
- every matched ID is in that reference's candidate list.

It writes to temporary files and renames them only after all checks pass.

Two stricter validators also exist. This repository's streaming validator needs the complete `artifacts/test.sqlite` index and checks that every target is an existing test S2/S3 ID. It also expects identical row order in both files and ends with `PASS`:

```powershell
.\.venv\Scripts\python.exe -u -c "from pathlib import Path; from src.submit import validate; validate('dataset/student_resource/dataset', 'artifacts/test.sqlite', 'combined/output/matching_results.tsv', 'combined/output/candidate_pairs.tsv', Path('combined/output/validation.sqlite'))"
if ($LASTEXITCODE -ne 0) { throw 'Combined validation failed; do not package this output.' }
```

The organizer's validator loads all candidate mappings, so it needs a lot of RAM:

```powershell
.\.venv\Scripts\python.exe dataset/student_resource/utils/validate_submission.py --matching combined/output/matching_results.tsv --candidate combined/output/candidate_pairs.tsv --test-dir dataset/student_resource/dataset/test
if ($LASTEXITCODE -ne 0) { throw 'Organizer validation failed.' }
```

Both commands expect the merged files under `combined/output/`.

The challenge rules allow only MIT/Apache 2.0 models up to 8 billion parameters and prohibit external business-identity lookup or enrichment. Combining the country outputs doesn't change either method's obligations.
