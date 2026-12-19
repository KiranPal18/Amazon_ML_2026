# Deadline recovery, 27 September 2026

At 20:11 IST the active command was `src.predict --workers 1 --batch-size 128`.
France was complete (259,452 references) and India had 145 completed batches. The
old unattended runner had stopped. Its log ended at 18:17 and did not cover the
foreground one-worker run.

The deadline launcher uses 12 processes, one native thread per process, the same
trained model and thresholds, a 10,000-record cache per process, and the existing
128-reference checkpoint boundaries. It runs prediction, then submission merging
and strict validation. It is meant to run from a standalone Windows PowerShell
window instead of an editor terminal.

## Selected deadline filter and measured tradeoff

The final launcher uses **deadline_v2: first 8 candidates plus every candidate
with heuristic score >= 0.60**. This skips 62.09% of calibration candidate scoring.
Calibration macro F0.5 drops from 0.8920512504453955 to 0.8919499550927034, a
loss of 0.0001012953526921 (0.01013 percentage points). Four skipped pairs would
have passed the model's acceptance threshold. We rejected a more aggressive 0.65
cutoff: it saved only another 5.4% of pairs and lowered macro F0.5 to 0.8902161814.
These are repeated comparisons on the calibration set, not new audit results.
Retained pairs keep all their context features, and the model thresholds are
unchanged. The measurements are in `performance/deadline_levels.json`.

### Conservative version we tried first

Retrieve the original maximum of 64 candidates, then score the first 16 plus every
remaining candidate with heuristic score of at least 0.55. Each retained pair's
rank, candidate count, best-score gap and equal-name/address companion features are
computed over the complete retrieved group, so the trained model sees the same
inputs for retained pairs. The candidate TSV lists exactly the scored subset.

Using cached calibration features, the selected classifier and the unchanged
threshold/gate (0.67/0.77), this filter skipped 56,734 of 114,068 candidate pairs
(49.74%) across 1,790 references. Macro F0.5 stayed at 0.8920512504453955. India
stayed at 0.8510994076797875 and US at 0.9184123540070951, and precision and recall
were also unchanged on this calibration set. We didn't retrain or rerun full
prediction for this measurement, and the held-out audit set played no part in choosing it.

The skipped candidates included 21 labeled true pairs (seven in India), so
unchanged calibration metrics don't guarantee unchanged test predictions. We
accepted skipping some matches to make the deadline. Every S1 reference is still
processed and gets an output row. Completed full-scoring batches are kept, new
checkpoints record their scoring policy, and the final provenance counts references
under each policy.

Raw measurements: `performance/deadline_quality.json`, `deadline_tail.json` and
`deadline_selective_tail.json`. Synthetic checks confirm that retained features,
including candidate context, are unchanged. Five pipeline tests passed before we
wrote the final launcher instructions. Finishing on time depended on sustained
throughput, not just memory: from 20:18 we needed around 160 references/second to
leave about ten minutes for export and validation before 23:00.
