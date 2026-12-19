# Combined submission handoff — France + India/US

This guide is for the teammate assembling the final submission folder. France uses this repository's original full-scoring lexical/address retrieval and CatBoost model. India and US use the teammate's embedding-based model. Combining different methods by country is compatible with the supplied output requirements, provided the final files cover every test Source 1 reference and both methods satisfy the competition rules.

The teammate's encoder, matching model, licenses, validation scores and file contents have not been inspected here. Record their actual details in the combined documentation before packaging. This guide does not claim a combined leaderboard score or that the combined outputs have already passed validation.

## 1. Country ownership and expected coverage

Read country from the supplied `dataset/student_resource/dataset/test/test_source1.tsv`. Keep entity IDs as strings, including their prefixes and leading zeros. Normalize country labels with strip/casefold for routing; preserve entity IDs exactly.

| Source 1 country | Method supplying both TSV rows | Data rows |
|---|---|---:|
| France | Original full-scoring CatBoost method in this repository | 259,452 |
| India | Teammate's embedding-based method | 809,986 |
| US | Teammate's embedding-based method | 663,106 |
| Total | Combined output | 1,732,544 |

Each final TSV must have **1,732,545 lines including its single header**. These counts are sanity checks; validation must also compare the exact reference-ID set with test Source 1.

This is country routing, so the models' embedding dimensions, scores and thresholds can differ. Preserve each method's selected thresholds. There is no need to average scores, merge candidate sets across methods for a reference, or retrain either model just to combine the files. Fail on an unexpected country rather than silently dropping its rows.

## 2. Files to obtain from the France contributor

Use these files together:

```text
output/france_only_original/matching_results.tsv
output/france_only_original/candidate_pairs.tsv
output/france_only_original/provenance.json
```

The two TSVs are a France-only slice, with **259,452 data rows each**. The provenance records the model identity and full-scoring policy. `output/france_comparison.tsv` is an earlier matching-only comparison file; the two-file export above is the handoff input.

If the two-file export has not yet been created, the France contributor can run the following from the original repository in PowerShell, using the existing virtual environment, complete France checkpoints and complete test index:

```powershell
.\.venv\Scripts\python.exe -u -m src.export_country --country france --out output/france_only_original
if ($LASTEXITCODE -ne 0) { throw 'France export failed; keep the checkpoint files and inspect the error.' }
```

This exports and validates existing checkpoints; it does not train or predict. The exporter rejects batches marked as using deadline filtering. It also refuses to overwrite existing output or temporary files. If the destination already exists and needs another export, choose a new `--out` folder and use that folder consistently for the handoff.

The France method uses:

- Country-specific lexical/name/address retrieval, route limit 32, at most 64 final candidates per reference, and bridge retrieval depth 2.
- The original 95-feature `full` CatBoost ensemble: `full_42.cbm` and `full_2026.cbm`.
- Match threshold **0.67** and reference top-score gate **0.77**.
- Full scoring of every retained candidate; no deadline filter or weak-tail skipping for France.

The detailed EDA, feature selection, heuristic results and ablations are in `README.md`, with supporting reports under `reports/` and `artifacts/model/`. France was assigned this method because time and local hardware were limited: RTX 3050 Laptop GPU with 4 GB VRAM and about 7.34 GiB usable system RAM. The model was fitted on labeled US/India training data and applied to France, which has no supplied labels. The **0.899172 audit macro F0.5** is a local US/India holdout result, not a France or combined test score.

## 3. Files to obtain from the India/US contributor

Obtain both `matching_results.tsv` and `candidate_pairs.tsv` from the same prediction run, plus its source code, model configuration, trained weights or exact downloadable checkpoint/version, dependency versions, licenses and validation report.

The accepted India/US portion must contain **1,473,092 data rows** in each TSV. If the teammate's files already cover all countries and contain France predictions or empty France placeholders, select only the **India and US Source 1 IDs from the authoritative test file** before adding the France slice. Retain empty India/US predictions as valid no-match rows.

For the candidate file, use the exact final candidate set passed to the matching stage before its final decision. If the embedding pipeline retrieves a larger pool and filters it before a classifier or reranker, report the post-filter set that was actually scored. If embedding similarity is itself the final matching model, document that decision stage and the candidate set evaluated there. Export the candidates from the original run; reconstructing them from only the predicted matches loses the required inference provenance.

## 4. Merge contract

Implement or use a TSV merge with the following behavior:

1. Build the reference-ID-to-country lookup from test Source 1.
2. Read the France matching/candidate pair and the teammate's matching/candidate pair. Check the headers and pair rows by Source 1 ID, even if input order differs.
3. Select France rows from the France method and India/US rows from the embedding method in **both** files. Ignore the teammate's France placeholders when routing; reject unknown IDs and duplicate selected rows.
4. Require exactly one selected matching row and one selected candidate row for every required test reference. A missing row is an error; a present row with an empty list is a valid prediction.
5. Write the final two files in the same order, preferably test Source 1 order, with one header each. Preserve the selected ID lists and empty values.
6. Validate the merged files before packaging or uploading.

Simple concatenation is sufficient only when the country slices have already been checked for disjoint IDs and complete coverage, their matching/candidate rows have identical order, and all extra headers are removed. ID-based routing is safer when either input contains all-country placeholders. A disk-backed SQLite merge or streaming approach avoids loading the large candidate file into a pandas DataFrame on the 8 GB machine.

Use UTF-8, preferably without a BOM, literal tab delimiters and LF line endings. The exact headers are:

```text
source1_entity_id	matched_entity_ids
```

```text
source1_entity_id	candidate_entity_ids
```

ID lists are comma-separated, with no added spaces or quoting. A no-match row contains the Source 1 ID, a tab and an empty second field; do not write `NaN`, `None`, `[]` or an empty-string quote. Keep that row even when it has no candidates.

Validation must establish that every required reference appears exactly once in each file, there are no extra references, every target is an existing test S2/S3 ID, there are no duplicate IDs within a list, and each reference's matched IDs are a subset of its candidate IDs. Targets without an accepted match need no separate output rows: the TSVs are keyed by Source 1, not by every Source 2/3 record.

## 5. Validate the combined files

Place merged files at `combined/output/matching_results.tsv` and `combined/output/candidate_pairs.tsv` relative to this original repository. The following command uses its existing strict validator and complete `artifacts/test.sqlite` index, checks all target IDs, and streams the candidate lists. Run it from this repository with its virtual environment:

```powershell
.\.venv\Scripts\python.exe -u -c "from pathlib import Path; from src.submit import validate; validate('dataset/student_resource/dataset', 'artifacts/test.sqlite', 'combined/output/matching_results.tsv', 'combined/output/candidate_pairs.tsv', Path('combined/output/validation.sqlite'))"
if ($LASTEXITCODE -ne 0) { throw 'Combined validation failed; do not package this output.' }
```

The complete test index must correspond to the supplied test S2/S3 files. Successful validation ends with `PASS` and confirms all references, target IDs and subsets. This local validator additionally expects identical row order in both output files. Save the validation log with the handoff records.

The organizer's standalone validator is also available:

```powershell
.\.venv\Scripts\python.exe dataset/student_resource/utils/validate_submission.py --matching combined/output/matching_results.tsv --candidate combined/output/candidate_pairs.tsv --test-dir dataset/student_resource/dataset/test
if ($LASTEXITCODE -ne 0) { throw 'Organizer validation failed.' }
```

The organizer validator can use substantial RAM because it loads candidate mappings; a resource failure does not establish that the output is invalid or valid. The strict streaming check above is suitable for this repository's limited-memory machine. File counts or completed checkpoint markers alone do not prove that the merged TSVs are correct.

## 6. Assemble the final folder

Follow the organizer's ZIP structure:

```text
<team_name>_submission.zip
  output/
    matching_results.tsv
    candidate_pairs.tsv
  code/
    business_entity_resolution/
      src/
        france/                  # France implementation
        india_us/                # Teammate's implementation
        <country merge code>     # Actual routing/merge/validation code
      README.md                  # Combined end-to-end instructions
      requirements.txt           # Exact combined dependencies
      models/                    # Model bundles/configuration as documented
      reports/                   # EDA and local evaluation evidence
  Documentation_template.md      # Filled combined methodology
```

The required output files must be directly under `output/`, not only inside country folders. Extra provenance and reports can be included alongside the required structure. ZIP the folder contents so `output/`, `code/` and `Documentation_template.md` are at archive root.

Preserve Python package imports when organizing the source: keep each method's package and its `__init__.py` files intact, and document the working directory/module invocation used to run it. If nesting changes import paths, update and verify the documented commands before packaging. Include this repository's helper scripts, model bundle, both CatBoost model files and aliases/configuration needed for France. Retain EDA evidence rather than copying only the output TSVs.

Record exact teammate encoder/checkpoint revision, matching model, retrieval limits, thresholds, preprocessing, fine-tuning procedure if any, validation split and metrics. Include weights or a precise permitted retrieval procedure according to the submission requirements. Reconcile dependency versions; if the two methods require different environments, document both pinned environments and their invocations in the combined README. Keep virtual environments, raw dataset copies and rebuildable caches out of the ZIP unless the organizer requires them.

The existing `src.submit` merges this repository's own prediction shards; it does not ingest the teammate's external TSVs. The existing `src.package` fills documentation for one CatBoost bundle. For the combined submission, use the actual country merge code and assemble the combined package with both implementations and a rewritten methodology document.

## 7. Combined methodology wording

Use the following as a starting paragraph, then add the teammate's actual method details:

> Our final system routes test Source 1 records by country. For France we use the original full-scoring name/address retrieval and a 95-feature CatBoost ensemble. For India and US we use our teammate's embedding-based entity-resolution pipeline. Limited time and local laptop RAM/GPU capacity led us to use the CatBoost inference path only for France in the final submission. Each method exports its own final matches and the exact candidates evaluated by its matching stage. We combine both TSVs by Source 1 country and validate coverage, target-ID existence and the match-subset requirement.

The combined `README.md` must explain data preparation, training or weight loading, country prediction, candidate export, the actual merge command and final validation. Fill the root `Documentation_template.md` with both methods, team/member details, model licenses and results. Retain France's EDA conclusions and clearly attribute its holdout metrics to US/India training validation. Add the teammate's own validation results with their split and metric definition; scores from different splits are not directly comparable. Report a combined validation or leaderboard score only after measuring it.

The supplied rules require MIT/Apache 2.0 models up to 8 billion parameters and prohibit external business-identity lookup or enrichment. Verify the teammate's exact embedding checkpoint and any reranker against those rules. Combining country outputs does not change either method's obligations.

Upload the validated combined `output/matching_results.tsv` to the leaderboard. Include **both** validated combined TSVs and the reproducible code/documentation in the final ZIP.

This handoff guide was written without running training, inference, export, merge or validation.
