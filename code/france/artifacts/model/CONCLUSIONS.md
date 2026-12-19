# Experiment conclusions

We selected the model and thresholds on calibration anchors. Audit anchors were used only for this final report.

| Variant | Calibration macro F0.5 | Audit macro F0.5 |
|---|---:|---:|
| heuristic | 0.767343 | 0.765479 |
| basic | 0.868487 | 0.865800 |
| no_numeric | 0.886377 | 0.890181 |
| no_script | 0.891967 | 0.897799 |
| full | 0.892051 | 0.899172 |

Selected by calibration: **full**; policy: {'threshold': 0.67, 'gate': 0.77, 'macro_f05': 0.8920512504453955}.

These scores hold for this US/India split. France has no labels, so we can't measure it.

592 audit anchors had at least one mismatch; all of them are listed in audit_errors.json.
Feature importance is descriptive. The removal ablations below are better evidence of what each feature group adds. Every group improved calibration macro F0.5:
- Full minus basic: +0.023564 calibration macro F0.5.
- Full minus no_numeric: +0.005675 calibration macro F0.5.
- Full minus no_script: +0.000084 calibration macro F0.5.
