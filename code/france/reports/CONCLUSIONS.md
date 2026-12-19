# Findings and experiment ledger

Initial handoff status: data inspection and synthetic correctness checks completed;
large runs were left to the user. The user has since completed full-corpus indexing,
GPU fitting and ablations. Current measured results and the inference performance
fix are recorded below; the original EDA/design notes remain as a historical record.

## Update after the local run

The selected full model has calibration macro F0.5 **0.892051** and audit macro
F0.5 **0.899172**. These use the new grouped split and are not directly comparable
to the previously reported E5 scores. Candidate recall in this run was **84.64%**
overall (India 78.68%, US 88.68%); improving retrieval quality is still an open
modeling opportunity. This speed fix deliberately preserves the current candidate
behavior and does not claim a recall improvement.

228 test-France batches (29,184 references) were saved at performance inspection.
The speed fix reproduced one complete batch's candidate, match and score TSVs
byte for byte in 10.09 seconds versus its original 103.58 seconds. Cross-country
candidate/feature parity also passed; 912 original checkpoint files were unchanged.
See [PERFORMANCE.md](PERFORMANCE.md) for the cause, checks, limitations and resume
command. The final all-country submission has not yet been generated.

## Existing results supplied by the user

| Previous approach | Validation macro F0.5 | Macro precision | Macro recall | Threshold |
|---|---:|---:|---:|---:|
| E5-small hybrid | 0.89043 | 0.93695 | 0.80100 | 0.61 |
| E5-base hybrid | 0.88942 | 0.93651 | 0.79876 | 0.62 |

The E5-base pipeline used 50,000 fit and 10,000 validation references. Its reported
combined candidate recall was 88.14%, versus 86.18% for lexical retrieval alone.
These are user-reported local validation results, not measurements rerun here.
The new grouped split is different, so its scores will not be directly comparable.

Conclusion: a larger encoder did not improve that experiment. About 11.86% of true
links were unreachable by its classifier. Increasing retrieval diversity is a
specific opportunity; it is not evidence that this new retriever has already won.

## Exact dataset facts

See `eda/census.json` and `eda/EDA.md` for all source counts and missingness.

- Training: 2,206,821 S1 references; 5,034,616 S2 and 5,285,603 S3 records.
- Test: 1,732,544 S1 references; 4,887,273 S2 and 5,082,316 S3 records.
- Test S1: 663,106 US; 809,986 India; 259,452 France.
- Training singletons: 123,247 / 2,206,821 = 5.58%.
- True match counts range from 0 to 11 in training; this is descriptive and is
  not used as a hard prediction cap for test.
- S1 has no missing names or addresses in either split. S2/S3 have 344,883 empty
  training addresses and 265,506 empty test addresses. Name-only routes remain necessary.
- All training S1 names are ASCII; 40,789 test S1 names are non-ASCII. Keep
  accent normalization even though no training anchor demonstrates that condition.
- Roughly 17.3 trillion test pairs exist before any reduction. A full all-pairs
  heuristic comparison is not practical on this laptop. Candidate generation is
  still necessary, although the matching logic goes beyond ordinary ER baselines.

## Labeled-sample evidence

We uniformly reservoir-sampled 4,000 S1 records with seed 2026, then read their
13,825 labeled target records. This is descriptive EDA, not a validation set or
proof of heuristic precision. Source rows were not truncated to the first N rows.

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

AnyAscii reduced pairs with name ratio <50% from 1,067 in the initial Unidecode
analysis to 666. This is an improvement in a similarity proxy, not a measured
classification or leaderboard improvement. It also permits a permissive software
dependency license. The initial `positive_patterns.json` preserves the original
measurements; `final_normalization_patterns.json` records the final implementation.

Two initial EDA labels need precise interpretation: `cross_script_name` meant only
different ASCII/non-ASCII status and includes Latin accents; `postal_conflict`
meant different 5–6 digit tokens and includes street numbers. The final code uses
Unicode script families and calls the latter **long-number evidence**, without
claiming reliable postcode extraction.

## Decisions and their limits

1. Use a small CatBoost model over numerical evidence. GPU support was detected on
   the RTX 3050 Laptop GPU (4 GB); full training has not been run.
2. Keep learned spelling/abbreviation maps restricted to fit-partition labels.
   Their accepted correspondences and support counts will be written to aliases.json.
   An alias is a feature/retrieval aid, never a standalone merge instruction.
3. Retrieve independently through names, addresses, character grams and consonant
   forms, then do one bounded expansion through a strong alternate record.
   Each expanded pair still gets independently scored against the original S1.
4. Do not impose one match per source. Multiple S2 and S3 records can match an S1.
   Optional global target-owner resolution is a separate, unvalidated variant.
5. Tune the actual macro F0.5, not pairwise F1 or pooled F0.5. Keep all singleton
   references and unretrieved true links in its denominator. A top-score gate can
   suppress a whole reference's tentative links when evidence is weak.
6. Brand-group split prevents identical normalized names leaking across partitions.
   Different spellings of a brand can still fall into different groups. Dev, calibration,
   and audit have separate roles. Audit results are never used for automatic selection.
7. France quality remains unknown. Generic numeric/string features support transfer;
   US→India or India→US checks are proxies, not a substitute for France labels.
8. Full-corpus retrieval is mandatory even for the small pilot. Evaluating against
   only sampled targets would make false positives and candidate recall unrealistically easy.
9. About 7.34 GiB RAM was visible, with 1.05 GiB free at inspection. Disk-backed
   retrieval, small batches, pair caps, one or two workers, and resumability are
   necessary. Index size and full-run throughput are not yet measured.
10. The output candidate file is the exact post-reranking candidate set scored by
    the selected classifier. Every final match must be in it. Country runs can be
    resumed independently; merging refuses incomplete countries.

## What the local runs will establish

- `retrieval_report.json`: pair recall, complete-reference recovery, official
  macro F0.5 oracle ceiling, candidate counts, and seconds per reference.
- `diagnostics/CONCLUSIONS.md`: positive/negative support and precision for each
  heuristic, by country. Low-support rules remain uncertain.
- `model/CONCLUSIONS.md`: heuristic and model/feature ablations, calibration
  selection, untouched audit score, and explicit effect of removed feature groups.
- `model/audit_errors.json`: every audit reference with a false positive, false
  negative, or retrieval miss. `feature_importance.tsv` is descriptive, not causal.
- `output/provenance.json`: configuration/model identity and output country counts.

## Checks performed

Synthetic checks cover singleton and missed-candidate scoring, numeric zero
normalization, Hindi combining marks, unseen-country retrieval, exact scored
candidate output, rejection of matches outside the candidate set, and tiny invented
numerical-data training/report generation. They pass.
They do not establish retrieval recall, model quality, full-scale speed, or a winning score.
