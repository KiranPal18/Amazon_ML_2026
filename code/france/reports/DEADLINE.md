# Deadline recovery, 27 September 2026

At 20:11 IST the active command was `src.predict --workers 1 --batch-size 128`.
France was complete (259,452 references); India had 145 completed batches. The
old unattended runner was no longer active and its log ended at 18:17. That old
log did not describe the foreground one-worker run.

The deadline launcher uses 12 processes, one native thread per process, the same
trained model and thresholds, a 10,000-record cache per process, and existing
128-reference checkpoint boundaries. It runs prediction followed by submission
merging and strict validation. Launch from a standalone Windows PowerShell window
so closing Codex or VS Code does not close the terminal hosting prediction.

## Selected deadline filter and measured tradeoff

The final launcher uses **deadline_v2: first 8 candidates plus every candidate
with heuristic score >= 0.60**. This skips 62.09% of calibration candidate scoring.
The existing model's calibration macro F0.5 changes from 0.8920512504453955 to
0.8919499550927034, a reduction of 0.0001012953526921 (0.01013 percentage points).
Four skipped pairs exceeded the model's acceptance threshold. A more aggressive
0.65 cutoff was rejected: it saved only another 5.4% of pairs while lowering
macro F0.5 to 0.8902161814. The deadline_v2 choice gives a modest additional speed
margin with a small measured calibration loss, not a guaranteed test-set loss.
These are repeated calibration comparisons, not new independent audit results.
All retained pair context features and model thresholds remain unchanged.
The measurements are in `performance/deadline_levels.json`.

### Conservative version considered first

Retrieve the original maximum of 64 candidates, then score the first 16 and every
remaining candidate whose heuristic score is at least 0.55. Compute each retained
pair's rank, candidate count, best-score gap and equal-name/address companion
features using the complete retrieved group. This preserves the trained model's
inputs for retained pairs. The candidate TSV includes exactly the scored subset.

Using cached calibration features, the selected existing classifier and unchanged
threshold/gate (0.67/0.77), the filter skipped 56,734 of 114,068 candidate pairs
(49.74%) across 1,790 references. Macro F0.5 remained 0.8920512504453955. India
remained 0.8510994076797875 and US 0.9184123540070951. Precision and recall also
remained unchanged on this calibration set. No training or full prediction run
was repeated for this measurement; the held-out audit was not used to select it.

There were 21 labeled true pairs among the skipped retrieved candidates (seven
in India). This is an approximation: unchanged calibration metrics do not prove
unchanged test predictions. The user prioritized the deadline and authorized
skipping some matches. Every S1 reference still gets processed and an output row.
Completed full-scoring batches are preserved, and new checkpoints mark their
scoring policy. Final provenance records reference counts for both policies.

Raw measurements: `performance/deadline_quality.json`, `deadline_tail.json` and
`deadline_selective_tail.json`. Synthetic checks verify retained-feature equality
including candidate context. Five pipeline tests passed before the final launcher
instructions. A completion time requires sustained throughput; memory capacity
alone is not a speed guarantee. Around 160 references/second is needed from 20:18
to leave approximately ten minutes for export and validation before 23:00.
