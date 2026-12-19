# Amazon ML Challenge 2026 — France-only entity-resolution run

This repository contains the full original entity-resolution model and a **France-only output slice**. It uses the trained `full` CatBoost model, its saved 64-candidate retrieval pipeline, the original 0.67 match threshold and 0.77 reference-level gate. The France checkpoints were produced with full candidate scoring. The later deadline filter is not used for France.

**Scope:** This method supplies the **France component of the combined team submission**; a teammate's embedding-based method supplies India and US. France was run separately because the available time, RAM and laptop compute budget were limited. Its **259,452 France references** combine with **809,986 India** and **663,106 US** references to cover all **1,732,544 test references**. Both the matching and candidate files must be combined using the same country routing. The France slice alone is incomplete for portal upload. France has no labeled training data; there is no France validation or leaderboard score in this report. See [README_COMBINED_HANDOFF.md](README_COMBINED_HANDOFF.md) for the merge and packaging instructions.

## Data and EDA

The full census counted 2,206,821 training references, 5,034,616 Source 2 records and 5,285,603 Source 3 records. The test set has 1,732,544 references, 4,887,273 Source 2 records and 5,082,316 Source 3 records. Test references comprise 663,106 US, 809,986 India and 259,452 France. Training labels cover US and India only.

A uniform 4,000-reference training sample supplied 13,825 positive pairs for descriptive analysis. The full training labels contain 123,247 references with no matches (5.58%); match counts range from zero to eleven. This supports explicit no-match handling and multiple matches per reference.

Final-normalization findings on those 13,825 pairs:

| Observation | Count | Consequence |
|---|---:|---|
| Exact normalized core name | 6,734 (48.71%) | Strip common legal suffixes for one view, while retaining the unstripped name. |
| No shared name token | 1,919 (13.88%) | Do not require shared name words; keep address and character-based retrieval. |
| Different Unicode script families | 1,036 (7.49%); 1,035 were India pairs | Preserve native text and transliterated views; use address evidence for cross-script pairs. |
| Disjoint number tokens after leading-zero normalization | 677 (4.90%) | Treat number conflicts as evidence, not a hard rejection; numbering includes units and street numbers. |
| Strong address token overlap with weak name similarity | 419 (3.03%) | Retain address-first candidates but let the classifier assess them. |
| Compact-name view improves similarity by >0.10 | 554 (4.01%) | Keep a compact view for glued/domain-like names. |
| OCR view improves similarity by >0.10 | 14 (0.10%) | Keep OCR relaxation as a small supporting signal, not a primary rule. |

These measurements describe sampled true pairs. They are not independent, and do not establish precision on unseen records. The earlier rough “cross-script” and postcode-like counts used broader proxies; the figures above use final Unicode script and zero-normalized number views.

## Resolution approach

1. **Keep several views of each record.** The pipeline retains the original text and creates normalized ASCII, legal-suffix-reduced, native-script, alias, compact, OCR-relaxed, and consonant views. It standardizes common street abbreviations and canonicalizes numbers so `005` and `5` agree. It does not infer that all long numbers are postcodes.
2. **Retrieve candidates through independent routes.** A disk-backed SQLite index combines exact core-name and address-key lookup with rare name tokens, address-token combinations, name/address intersections, name trigrams, and consonant forms. A single bounded bridge step adds records that share a strong candidate's name or address. Every bridge result is compared directly with the original reference; matches are not inherited by transitivity. Candidate selection preserves representation from Sources 2 and 3 and is capped at 64 records per reference.
3. **Measure heuristics; do not turn weak rules into automatic matches.** On fit candidate pairs, exact name-and-address agreement had 99.88% precision (1,719 examples). Strong name with a conflicting number had only 0.85% precision (88,432 examples). Strong address with a weak name had 26.45% precision overall, with different US/India behavior. Cross-script plus strong-address agreement had 79.42% precision over 695 examples, 694 of them in India. Low-support acronym results are not dependable standalone rules. These precisions are conditional on the sampled candidate set, not leaderboard estimates.
4. **Score with CatBoost.** The selected `full` model is an ensemble of two small models (`full_42.cbm` and `full_2026.cbm`) using 95 numeric features. The features cover name/address edit and token similarity; IDF-weighted token overlap; native, transliterated, alias, compact, OCR and consonant agreement; acronym evidence; number overlap/conflict; route and rank; and candidate-group context. Record IDs are not matching features. A predicted pair must pass probability 0.67 and its reference must have a top probability of at least 0.77. No one-to-one constraint is imposed.
5. **Select features with validation ablations.** The heuristic-only baseline scored calibration/audit macro F0.5 of 0.767343/0.765479. A basic similarity model reached 0.868487/0.865800. Removing numeric features gave 0.886377/0.890181; removing script features gave 0.891967/0.897799. The selected full feature set scored **0.892051 calibration** and **0.899172 audit** macro F0.5. This supports retaining numeric and script evidence, though the script-feature gain over the no-script model was only 0.000084 on calibration. Feature importance is descriptive, not causal.

The reference split is grouped by normalized brand-like keys to reduce name leakage: approximately 60% fit, 15% development, 15% calibration and 10% audit. Early stopping uses development data; threshold and model selection use calibration. Audit is reported separately and was not used to select the model. The audited sample contained 1,219 references; 592 had at least one mismatch. France remains an unseen country with no local ground truth.

For the saved US/India training candidate set, pair recall was 84.64% overall (78.68% India; 88.68% US), with an oracle macro F0.5 ceiling of 0.930393. Retrieval therefore remains the main recall limit: the classifier cannot recover a true record absent from its candidates. These are training validation diagnostics, not France or leaderboard measurements.

## France run and hardware limits

The final France slice was generated with the original full-scoring model and all retrieved candidates. Its completed prediction folder contains 2,027 batches covering 259,452 references. Existing full-scoring France checkpoint files were compared against the original implementation; one 128-reference batch reproduced the candidate, match and score TSVs byte-for-byte. France model quality cannot be measured because test labels are withheld.

The machine has an RTX 3050 Laptop GPU with 4 GB of VRAM and about 7.34 GiB usable system RAM. GPU support was used for model fitting; retrieval and these batched predictions are CPU/SQLite bound. Time and RAM limits motivated running and exporting France separately. The earlier E5-small and E5-base hybrid validations (0.89043 and 0.88942 macro F0.5) were user-reported experiments on different splits, so their scores should not be compared directly with this CatBoost evaluation.

## France-only files and reproducibility

From Windows PowerShell in the project folder, run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_france_original.ps1 -Workers 1
```

The script reuses the existing test index, trained model and France checkpoints; prediction is restricted to `france`, and it does not enable the deadline filter. It exports and validates two files under `output/france_only_original/`:

- `matching_results.tsv`: header `source1_entity_id<TAB>matched_entity_ids`.
- `candidate_pairs.tsv`: header `source1_entity_id<TAB>candidate_entity_ids`.

Each file has one row for every France Source 1 record, including an empty ID list when there is no prediction. Lists are comma-separated, contain no duplicate IDs, and matches are a subset of the scored candidate list. The country exporter checks reference coverage and ID existence against the supplied test index. `provenance.json` records that this is a France-only full-scoring slice. The existing `output/france_comparison.tsv` contains only the older matching column; use the two-file folder above when both files are needed.

The portal upload is the combined **matching_results.tsv** covering all **1,732,544 test references**. The final submission ZIP also requires the combined **candidate_pairs.tsv**. For this team submission, combine this France slice with the teammate's India/US files following [README_COMBINED_HANDOFF.md](README_COMBINED_HANDOFF.md); preserve each method's actual scored candidate sets.

## Reproduce the full training evaluation

These commands document the original training workflow; **they are not run by the France-only script**:

```powershell
.\.venv\Scripts\python.exe -u -m src.eda --sample 4000
.\.venv\Scripts\python.exe -u -m src.sample_analysis
.\.venv\Scripts\python.exe -u -m src.learn_aliases --out artifacts/aliases.json
.\.venv\Scripts\python.exe -u -m src.index --split train --index artifacts/train.sqlite --aliases artifacts/aliases.json
.\.venv\Scripts\python.exe -u -m src.prepare --sample 12000 --workers 1 --out artifacts/pairs
.\.venv\Scripts\python.exe -u -m src.train --pairs artifacts/pairs --out artifacts/model --ablate
.\.venv\Scripts\python.exe -u -m src.diagnose
```

Reported counts, EDA, heuristic diagnostics, feature ablations, errors, licenses and speed checks are saved in `reports/eda/`, `reports/diagnostics/`, `artifacts/model/`, `reports/PERFORMANCE.md` and `reports/CONCLUSIONS.md`. No business lookup, geocoding, external data enrichment, or pretrained text model is used in the selected CatBoost pipeline. CatBoost is Apache 2.0 licensed.
