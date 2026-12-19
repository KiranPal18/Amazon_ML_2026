# Experiment conclusions

Model and thresholds were selected on calibration anchors. Audit anchors were used only for this final report.

| Variant | Calibration macro F0.5 | Audit macro F0.5 |
|---|---:|---:|
| heuristic | 0.767343 | 0.765479 |
| basic | 0.868487 | 0.865800 |
| no_numeric | 0.886377 | 0.890181 |
| no_script | 0.891967 | 0.897799 |
| full | 0.892051 | 0.899172 |

Selected by calibration: **full**; policy: {'threshold': 0.67, 'gate': 0.77, 'macro_f05': 0.8920512504453955}.

A calibration improvement is evidence for this split, not a guaranteed leaderboard improvement. France remains unlabeled.

Audit anchors with any mismatch: 592; all mismatches are in audit_errors.json.
Feature importance is descriptive; feature-removal ablations provide stronger evidence of incremental value.
- Full minus basic: +0.023564 calibration macro F0.5. The extra feature group helped on calibration.
- Full minus no_numeric: +0.005675 calibration macro F0.5. The extra feature group helped on calibration.
- Full minus no_script: +0.000084 calibration macro F0.5. The extra feature group helped on calibration.
