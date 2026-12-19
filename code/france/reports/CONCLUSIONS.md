# Findings and experiment ledger

We started with data inspection and synthetic correctness checks, then ran full-corpus
indexing, GPU fitting and ablations. The measured results and the inference speed fix
come first below. The original EDA and design notes follow as a record of how we got there.

## Results from the local run

The selected full model has calibration macro F0.5 **0.892051** and audit macro
F0.5 **0.899172**. These use the new grouped split, so they can't be compared
directly with our earlier E5 scores. Candidate recall in this run was **84.64%**
overall (India 78.68%, US 88.68%), so retrieval is still where the most headroom
is. The speed fix keeps candidate behavior exactly as it was and does not change recall.

228 test-France batches (29,184 references) were saved when we profiled the run.
The speed fix reproduced one complete batch's candidate, match and score TSVs
byte for byte in 10.09 seconds, down from 103.58 seconds. Cross-country
candidate/feature parity also passed, and all 912 original checkpoint files were
unchanged. [PERFORMANCE.md](PERFORMANCE.md) has the cause, checks, limitations and
resume command.

## Earlier E5 results

| Previous approach | Validation macro F0.5 | Macro precision | Macro recall | Threshold |
|---|---:|---:|---:|---:|
| E5-small hybrid | 0.89043 | 0.93695 | 0.80100 | 0.61 |
| E5-base hybrid | 0.88942 | 0.93651 | 0.79876 | 0.62 |

The E5-base pipeline used 50,000 fit and 10,000 validation references. Its
combined candidate recall was 88.14%, versus 86.18% for lexical retrieval alone.
These came from a different validation split than the CatBoost scores.

The larger encoder did not help in that experiment. About 11.86% of true links
never reached its classifier, which made retrieval diversity the obvious thing to
work on.

## Exact dataset facts

See `eda/census.json` and `eda/EDA.md` for all source counts and missingness.

- Training: 2,206,821 S1 references; 5,034,616 S2 and 5,285,603 S3 records.
- Test: 1,732,544 S1 references; 4,887,273 S2 and 5,082,316 S3 records.
- Test S1: 663,106 US; 809,986 India; 259,452 France.
- Training singletons: 123,247 / 2,206,821 = 5.58%.
- True match counts range from 0 to 11 in training. We don't use this as a hard
  cap on test predictions.
- S1 has no missing names or addresses in either split. S2/S3 have 344,883 empty
  training addresses and 265,506 empty test addresses, so we still need name-only routes.
- All training S1 names are ASCII, but 40,789 test S1 names are non-ASCII. We kept
  accent normalization even though no training anchor exercises it.
- The test set has roughly 17.3 trillion pairs before any reduction. Comparing all
  of them is not practical on this laptop, so we still need candidate generation,
  even though the matching logic goes beyond a standard ER baseline.

## Labeled-sample evidence

We uniformly reservoir-sampled 4,000 S1 records with seed 2026 and read their
13,825 labeled target records. This is descriptive EDA, not a validation set.
We sampled across the whole file instead of taking the first N rows.

| Observation | Measurement | Consequence |
|---|---|---|
| Legal-suffix variation matters | Original exact normalized name: 25.19%; final exact core name: 48.71% | Keep both original and suffix-reduced features; suffix removal alone is unsafe for generic names. |
| True matches can have no common name word | 1,919 / 13,825 = 13.88% using final normalization; India 1,206 / 5,378 = 22.42% | Retain address and character routes. A shared-name-word requirement would lose true matches. |
| Actual script changes matter | 1,036 / 13,825 = 7.49%; 1,035 are India pairs | Preserve native text, transliterate, and use address evidence. French accents alone are not script changes. |
| Address agreement can rescue weak names | 419 / 13,825 = 3.03% have address token-set similarity >=95% and core-name ratio <50% after final normalization | Address-only retrieval is necessary; whether to accept these pairs requires negative examples. |
| Leading zeros cause false numeric conflicts | Disjoint-number positives decrease from 1,091 (7.89%) to 677 (4.90%) after integer normalization | Compare canonical numeric tokens, retaining numeric disagreement as a soft feature. |
| Remaining number conflicts are real | 677 positive pairs still have disjoint numeric tokens | Never reject all pairs with different house/unit numbers. |
| Domain-like/glued names occur | Compacting names improves ratio by >0.10 on 554 positives (4.01%) | Add compact-name features and character retrieval; not an automatic match rule. |
| Large OCR gains are uncommon | OCR relaxation improves ratio by >0.10 on 14 positives (0.10%) | Include a cheap auxiliary view, but do not expect it alone to drive a large gain. |
| No cross-country positive found | 0 / 13,825 sampled true links | Same-country retrieval is supported by this sample; rare cross-country errors remain unmeasured. |

Switching from Unidecode to AnyAscii cut pairs with name ratio <50% from 1,067 to
666. That improves a similarity proxy; we didn't measure a classification gain from
it. AnyAscii also has a permissive license. `positive_patterns.json` keeps the
initial measurements, and `final_normalization_patterns.json` records the final
implementation.

Two of the initial EDA labels are easy to misread. `cross_script_name` only meant
a different ASCII/non-ASCII status, so it includes Latin accents. `postal_conflict`
meant different 5–6 digit tokens, so it includes street numbers. The final code uses
Unicode script families and calls the latter **long-number evidence**, because we
can't reliably extract postcodes.

## Design decisions (made before the full runs)

1. Use a small CatBoost model over numerical evidence. GPU support was detected on
   the RTX 3050 Laptop GPU (4 GB); full training had not been run yet.
2. Learn spelling/abbreviation maps from fit-partition labels only. Their accepted
   correspondences and support counts go to aliases.json. An alias helps features
   and retrieval but never merges records on its own.
3. Retrieve independently through names, addresses, character grams and consonant
   forms, then do one bounded expansion through a strong alternate record.
   Each expanded pair is still scored against the original S1.
4. Don't impose one match per source. Multiple S2 and S3 records can match an S1.
   Optional global target-owner resolution is a separate, unvalidated variant.
5. Tune the actual macro F0.5, not pairwise F1 or pooled F0.5. Keep all singleton
   references and unretrieved true links in its denominator. A top-score gate can
   suppress all of a reference's tentative links when evidence is weak.
6. A brand-group split keeps identical normalized names from leaking across partitions.
   Different spellings of a brand can still land in different groups. Dev, calibration
   and audit have separate roles, and audit results are never used for automatic selection.
7. France quality remains unknown. Generic numeric/string features should transfer,
   but US→India or India→US checks are only proxies for France labels.
8. Use full-corpus retrieval even for the small pilot. Evaluating against sampled
   targets only would make false positives and candidate recall unrealistically easy.
9. About 7.34 GiB RAM was visible, with 1.05 GiB free when we checked. That called
   for disk-backed retrieval, small batches, pair caps, one or two workers and
   resumability. Index size and full-run throughput had not been measured yet.
10. The output candidate file is the exact post-reranking candidate set scored by
    the selected classifier, and every final match must be in it. Country runs can
    be resumed independently, and merging refuses incomplete countries.

## What each output contains

- `retrieval_report.json`: pair recall, complete-reference recovery, official
  macro F0.5 oracle ceiling, candidate counts and seconds per reference.
- `diagnostics/CONCLUSIONS.md`: positive/negative support and precision for each
  heuristic, by country. Low-support rules remain uncertain.
- `model/CONCLUSIONS.md`: heuristic and model/feature ablations, calibration
  selection, untouched audit score and the effect of each removed feature group.
- `model/audit_errors.json`: every audit reference with a false positive, false
  negative or retrieval miss. `feature_importance.tsv` is descriptive, not causal.
- `output/provenance.json`: configuration/model identity and output country counts.

## Checks performed

Synthetic checks cover singleton and missed-candidate scoring, numeric zero
normalization, Hindi combining marks, unseen-country retrieval, exact scored
candidate output, rejection of matches outside the candidate set, and training and
report generation on tiny invented numerical data. They all pass. They test
correctness only; recall, model quality and full-scale speed come from the real runs.
