# Diagnostic conclusions

Heuristic precision measured on **fit** candidate pairs, including naturally retrieved hard negatives.
Rules overlap; precision is conditional on this candidate population and is not a leaderboard score.

| Rule | Country | Support | Precision |
|---|---|---:|---:|
| exact_name_and_address | all | 1719 | 0.9988 |
| exact_name_and_address | india | 392 | 0.9949 |
| exact_name_and_address | us | 1327 | 1.0000 |
| exact_name_shared_number | all | 15218 | 0.6527 |
| exact_name_shared_number | india | 8838 | 0.4432 |
| exact_name_shared_number | us | 6380 | 0.9429 |
| strong_address_weak_name | all | 1410 | 0.2645 |
| strong_address_weak_name | india | 570 | 0.4123 |
| strong_address_weak_name | us | 840 | 0.1643 |
| strong_name_conflicting_number | all | 88432 | 0.0085 |
| strong_name_conflicting_number | india | 43485 | 0.0030 |
| strong_name_conflicting_number | us | 44947 | 0.0138 |
| ocr_improves_ratio | all | 64 | 0.2969 |
| ocr_improves_ratio | india | 29 | 0.3103 |
| ocr_improves_ratio | us | 35 | 0.2857 |
| compact_improves_ratio | all | 1361 | 0.4445 |
| compact_improves_ratio | india | 507 | 0.4004 |
| compact_improves_ratio | us | 854 | 0.4707 |
| cross_script_strong_address | all | 695 | 0.7942 |
| cross_script_strong_address | india | 694 | 0.7939 |
| cross_script_strong_address | us | 1 | 1.0000 |
| acronym_strong_address | all | 30 | 1.0000 |
| acronym_strong_address | india | 25 | 1.0000 |
| acronym_strong_address | us | 5 | 1.0000 |
| alias_improves_name | all | 0 | unmeasured |
| alias_improves_name | india | 0 | unmeasured |
| alias_improves_name | us | 0 | unmeasured |
| alias_improves_address | all | 2120 | 0.4278 |
| alias_improves_address | india | 97 | 0.5979 |
| alias_improves_address | us | 2023 | 0.4197 |

Retrieval pair recall: 84.6392%; oracle macro F0.5 ceiling: 0.930393.
Up to 200 missed true links with raw fields and features are saved for inspection.
Low-support precision estimates should not become automatic match rules. Numeric mismatches and name aliases remain model evidence.
