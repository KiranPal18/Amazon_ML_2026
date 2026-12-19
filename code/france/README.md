# Amazon ML Challenge 2026: France entity resolution

This folder holds our full entity-resolution model and the France-only slice of our submission. For France we used the trained `full` CatBoost model, its saved 64-candidate retrieval pipeline, the 0.67 match threshold and the 0.77 reference-level gate. Every France checkpoint was produced with full candidate scoring. The deadline filter we added later was not used for France.

**Scope:** We split the team submission by country. This pipeline produced France, and our E5 embedding pipeline produced India and US. We ran France on its own because we were short on time, RAM and laptop compute. Its **259,452 France references** plus **809,986 India** and **663,106 US** references cover all **1,732,544 test references**. The France slice can't be uploaded by itself: the matching and candidate files both had to be combined using the same country routing. France has no labeled training data, so we have no France validation or leaderboard score. [How the France output was combined](README_COMBINED_HANDOFF.md) describes the merge.

## Data and EDA

The full census counted 2,206,821 training references, 5,034,616 Source 2 records and 5,285,603 Source 3 records. The test set has 1,732,544 references, 4,887,273 Source 2 records and 5,082,316 Source 3 records. Test references split into 663,106 US, 809,986 India and 259,452 France. Training labels cover US and India only.

A uniform 4,000-reference training sample gave us 13,825 positive pairs for descriptive analysis. In the full training labels, 123,247 references have no match (5.58%), and match counts range from zero to eleven. So the model has to handle references with no match as well as references with several.

What we found on those 13,825 pairs after final normalization:

| Observation | Count | Consequence |
|---|---:|---|
| Exact normalized core name | 6,734 (48.71%) | Strip common legal suffixes for one view, while retaining the unstripped name. |
| No shared name token | 1,919 (13.88%) | Do not require shared name words; keep address and character-based retrieval. |
| Different Unicode script families | 1,036 (7.49%); 1,035 were India pairs | Preserve native text and transliterated views; use address evidence for cross-script pairs. |
| Disjoint number tokens after leading-zero normalization | 677 (4.90%) | Treat number conflicts as evidence, not a hard rejection; numbering includes units and street numbers. |
| Strong address token overlap with weak name similarity | 419 (3.03%) | Retain address-first candidates but let the classifier assess them. |
| Compact-name view improves similarity by >0.10 | 554 (4.01%) | Keep a compact view for glued/domain-like names. |
| OCR view improves similarity by >0.10 | 14 (0.10%) | Keep OCR relaxation as a small supporting signal, not a primary rule. |

These counts come from true pairs only and the rows are not independent of each other, so they tell us nothing about precision on unseen records. Our first rough "cross-script" and postcode-like counts used broader proxies. The table uses the final Unicode script and zero-normalized number views.

## Resolution approach

1. **Keep several views of each record.** We keep the original text and add normalized ASCII, legal-suffix-reduced, native-script, alias, compact, OCR-relaxed and consonant views. Common street abbreviations are standardized, and numbers are canonicalized so `005` and `5` agree. We don't assume every long number is a postcode.
2. **Retrieve candidates through independent routes.** A disk-backed SQLite index combines exact core-name and address-key lookup with rare name tokens, address-token combinations, name/address intersections, name trigrams and consonant forms. One bounded bridge step adds records that share a strong candidate's name or address. Each bridged record is still compared directly with the original reference, so matches are never inherited by transitivity. Candidate selection keeps records from both Source 2 and Source 3 and caps the list at 64 per reference.
3. **Measure heuristics before trusting them.** On fit candidate pairs, exact name-and-address agreement had 99.88% precision (1,719 examples). Strong name with a conflicting number had only 0.85% precision (88,432 examples). Strong address with a weak name reached 26.45% overall, and US and India behaved differently. Cross-script plus strong-address agreement reached 79.42% over 695 examples, 694 of them in India. Acronym rules had too little support to use alone. All of these precisions are measured on the sampled candidate set. We fed these signals to the classifier as features and did not turn any weak rule into an automatic match.
4. **Score with CatBoost.** The selected `full` model is an ensemble of two small models (`full_42.cbm` and `full_2026.cbm`) over 95 numeric features. The features cover name/address edit and token similarity; IDF-weighted token overlap; native, transliterated, alias, compact, OCR and consonant agreement; acronym evidence; number overlap/conflict; route and rank; and candidate-group context. Record IDs are not used as features. A predicted pair must have probability of at least 0.67, and its reference's top probability must be at least 0.77. We don't force one-to-one matching.
5. **Select features with ablations.** The heuristic-only baseline scored 0.767343/0.765479 calibration/audit macro F0.5. A basic similarity model reached 0.868487/0.865800. Removing numeric features gave 0.886377/0.890181, and removing script features gave 0.891967/0.897799. The full feature set scored **0.892051 calibration** and **0.899172 audit** macro F0.5. We kept numeric and script features, although script features added only 0.000084 on calibration over the no-script model.

We split references by normalized brand-like keys so the same name can't leak across partitions: roughly 60% fit, 15% development, 15% calibration and 10% audit. Early stopping used development data, and threshold and model selection used calibration. We only looked at audit for the final report. The audit set had 1,219 references, and 592 of them had at least one mismatch.

On the saved US/India training candidates, pair recall was 84.64% overall (78.68% India; 88.68% US), which caps oracle macro F0.5 at 0.930393. Retrieval is the main recall bottleneck, since the classifier can't recover a true record that never made it into the candidate list.

## France run and hardware limits

We generated the final France slice with the full-scoring model over all retrieved candidates. The finished prediction folder has 2,027 batches covering 259,452 references. We checked the existing France checkpoints against the original implementation: rerunning one 128-reference batch reproduced its candidate, match and score TSVs byte for byte.

We worked on an RTX 3050 Laptop GPU with 4 GB of VRAM and about 7.34 GiB of usable RAM. The GPU was used for model fitting. Retrieval and batched prediction are bound by CPU and SQLite. These limits are why we ran and exported France separately. Our earlier E5-small and E5-base hybrid experiments scored 0.89043 and 0.88942 macro F0.5, but on different splits, so those scores can't be compared directly with the CatBoost results.

## France-only files and reproducibility

From Windows PowerShell in the project folder, run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_france_original.ps1 -Workers 1
```

The script reuses the existing test index, trained model and France checkpoints. It predicts only `france` and leaves the deadline filter off. It exports and validates two files under `output/france_only_original/`:

- `matching_results.tsv`: header `source1_entity_id<TAB>matched_entity_ids`.
- `candidate_pairs.tsv`: header `source1_entity_id<TAB>candidate_entity_ids`.

Each file has one row for every France Source 1 record, with an empty ID list when there is no prediction. Lists are comma-separated with no duplicate IDs, and every match also appears in the scored candidate list. The country exporter checks reference coverage and that every ID exists in the supplied test index. `provenance.json` marks the output as a France-only full-scoring slice. The older `output/france_comparison.tsv` has only the matching column, so use the two-file folder above when you need both files.

The portal upload is the combined **matching_results.tsv** covering all **1,732,544 test references**, and the final submission ZIP also needs the combined **candidate_pairs.tsv**. We built both by merging this France slice with the India/US files from our E5 pipeline. See [How the France output was combined](README_COMBINED_HANDOFF.md).

## Reproduce the full training evaluation

These commands are the original training workflow. **The France-only script does not run them**:

```powershell
.\.venv\Scripts\python.exe -u -m src.eda --sample 4000
.\.venv\Scripts\python.exe -u -m src.sample_analysis
.\.venv\Scripts\python.exe -u -m src.learn_aliases --out artifacts/aliases.json
.\.venv\Scripts\python.exe -u -m src.index --split train --index artifacts/train.sqlite --aliases artifacts/aliases.json
.\.venv\Scripts\python.exe -u -m src.prepare --sample 12000 --workers 1 --out artifacts/pairs
.\.venv\Scripts\python.exe -u -m src.train --pairs artifacts/pairs --out artifacts/model --ablate
.\.venv\Scripts\python.exe -u -m src.diagnose
```

Counts, EDA, heuristic diagnostics, feature ablations, errors, licenses and speed checks are saved in `reports/eda/`, `reports/diagnostics/`, `artifacts/model/`, `reports/PERFORMANCE.md` and `reports/CONCLUSIONS.md`. The selected CatBoost pipeline uses no business lookup, geocoding, external data enrichment or pretrained text model. CatBoost is Apache 2.0 licensed.
