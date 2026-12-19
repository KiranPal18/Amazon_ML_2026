# Measured EDA

Random seed 2026; 4,000 uniformly reservoir-sampled train anchors.

Counts below are exact full-file counts. Positive-pair patterns are sample estimates.

| File | Rows | Countries |
|---|---:|---|
| train_source1 | 2,206,821 | {'US': 1323633, 'India': 883188} |
| train_source2 | 5,034,616 | {'India': 2017799, 'US': 3016817} |
| train_source3 | 5,285,603 | {'US': 3170056, 'India': 2115547} |
| test_source1 | 1,732,544 | {'US': 663106, 'France': 259452, 'India': 809986} |
| test_source2 | 4,887,273 | {'India': 2312565, 'France': 703378, 'US': 1871330} |
| test_source3 | 5,082,316 | {'India': 2405000, 'France': 731615, 'US': 1945701} |

Ground-truth anchors: 2,206,821; singletons: 123,247 (5.58%).

| Positive-pair pattern | Count | Fraction |
|---|---:|---:|
| pairs | 13,825 | 100.00% |
| country_mismatch | 0 | 0.00% |
| exact_name | 3,483 | 25.19% |
| exact_core_name | 6,730 | 48.68% |
| exact_address | 1,628 | 11.78% |
| address_token_set_95 | 6,947 | 50.25% |
| name_ratio_below_50 | 1,067 | 7.72% |
| no_shared_name_token | 2,052 | 14.84% |
| no_shared_address_token | 653 | 4.72% |
| disjoint_numbers | 1,091 | 7.89% |
| postal_conflict | 50 | 0.36% |
| cross_script_name | 1,994 | 14.42% |
| strong_address_weak_name | 650 | 4.70% |

These are positive-pair statistics, not heuristic precision estimates. Negative retrieval examples are required before trusting any matching rule.
