# Diagnostic conclusions

Heuristic precision measured on **fit** candidate pairs, including naturally retrieved hard negatives.
Rules overlap; precision is conditional on this candidate population and is not a leaderboard score.

| Rule | Country | Support | Precision |
|---|---|---:|---:|
| exact_name_and_address | all | 271 | 0.9963 |
| exact_name_and_address | india | 56 | 0.9821 |
| exact_name_and_address | us | 215 | 1.0000 |
| exact_name_shared_number | all | 2526 | 0.6358 |
| exact_name_shared_number | india | 1474 | 0.4213 |
| exact_name_shared_number | us | 1052 | 0.9363 |
| strong_address_weak_name | all | 224 | 0.2411 |
| strong_address_weak_name | india | 75 | 0.4267 |
| strong_address_weak_name | us | 149 | 0.1477 |
| strong_name_conflicting_number | all | 13407 | 0.0095 |
| strong_name_conflicting_number | india | 6702 | 0.0036 |
| strong_name_conflicting_number | us | 6705 | 0.0154 |
| ocr_improves_ratio | all | 11 | 0.1818 |
| ocr_improves_ratio | india | 5 | 0.0000 |
| ocr_improves_ratio | us | 6 | 0.3333 |
| compact_improves_ratio | all | 205 | 0.5073 |
| compact_improves_ratio | india | 61 | 0.3770 |
| compact_improves_ratio | us | 144 | 0.5625 |
| cross_script_strong_address | all | 92 | 0.8261 |
| cross_script_strong_address | india | 92 | 0.8261 |
| cross_script_strong_address | us | 0 | unmeasured |
| acronym_strong_address | all | 7 | 1.0000 |
| acronym_strong_address | india | 6 | 1.0000 |
| acronym_strong_address | us | 1 | 1.0000 |
| alias_improves_name | all | 0 | unmeasured |
| alias_improves_name | india | 0 | unmeasured |
| alias_improves_name | us | 0 | unmeasured |
| alias_improves_address | all | 317 | 0.4132 |
| alias_improves_address | india | 21 | 0.4286 |
| alias_improves_address | us | 296 | 0.4122 |

Retrieval pair recall: 84.8079%; oracle macro F0.5 ceiling: 0.929849.
Up to 200 missed true links with raw fields and features are saved for inspection.
Low-support precision estimates should not become automatic match rules. Numeric mismatches and name aliases remain model evidence.
