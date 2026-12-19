# What we tried, and how we got to the final submission

The task: for every Source 1 business record, find all the Source 2/3 records
for the same business. Scoring is **row-wise macro F0.5**. It weights precision
over recall, and rows with no match count too. The test set has **1.73M queries**
against **~10M targets** across US, India and France. That's ~17 trillion possible
pairs, so everything we built follows the same shape: retrieve candidates, score
the pairs, apply a threshold.

## The short version

```
0.755  our first attempt (different setup)
  │
0.769  lexical-only FAISS retrieval + XGBoost ........ candidate recall 64%
  │      └─ bottleneck: the true match was never retrieved
0.880  + name-only / address-only / exact-name routes  candidate recall 86%
  │      + Qwen3-Embedding-0.6B dense neighbours (sampled)
0.890  swap to multilingual-E5-small, RRF fusion, 50k fit rows .. recall 88%
  │
0.889  E5-base (768-d): +recall, but no F0.5 gain → bigger encoder ≠ better
  │
~0.95  LEADERBOARD: E5 hybrid on all countries (India, US and France)
  │      └─ hypothesis: France (no training labels) is what's pulling us down
  │
  ├── India + US:  keep the E5 hybrid + XGBoost        (code/india_us)
  └── France:      new France-only model: multi-view   (code/france)
                   lexical retrieval + CatBoost
                   ── merged by country ──►  ~0.98 public leaderboard
```

The 0.769 → 0.890 scores are macro F0.5 on our own held-out queries, not the
leaderboard. Runs 1–2 used 20k fit / 5k validation queries and runs 3–4 used
50k / 10k, so part of the later gain comes from the bigger sample.

---

## Phase 1: E5 + XGBoost pipeline (all countries)

| # | Experiment | Retrieval | Cand. recall | Val. macro F0.5 | Threshold | Report |
|---|---|---|---:|---:|---:|---|
| 0 | First attempt | – | – | 0.755 | – | – |
| 1 | Lexical only | hashed char/word vectors (512-d), one FAISS index | 64.5% | 0.7687 | 0.64 | [01](training_reports/01_lexical_only.json) |
| 2 | Multi-route lexical + Qwen3 | + name-only, address-only, exact-name blocks; Qwen3-Embedding-0.6B on 10% targets / 35% queries | 86.1% lexical → 86.4% fused | 0.8797 | 0.60 | [02](training_reports/02_lexical_routes_qwen3.json) |
| 3 | E5-small hybrid | same lexical routes + `multilingual-e5-small` (384-d) on 25% targets / 100% queries, reciprocal-rank fusion, ≤48 cands/source | 86.2% → 88.2% | **0.8904** | 0.61 | [03](training_reports/03_e5_small.json) |
| 4 | E5-base hybrid | same, `multilingual-e5-base` (768-d) | 86.2% → 88.1% | 0.8894 | 0.62 | [04](training_reports/04_e5_base.json) |

### What each step taught us

- **1 → 2 (+0.11 F0.5): retrieval was the bottleneck.** With one combined
  index, a third of the true matches never reached the classifier at all. Adding separate name-only and address-only
  routes and exact-name blocks raised candidate recall from 64% to 86%. Most of
  the gain came from these lexical routes. The Qwen embeddings added only 0.3
  points of recall, because we could afford to embed only a small sample of
  records.
- **2 → 3 (+0.011): a cheaper encoder we could run on everything.** E5-small is
  smaller than Qwen3-0.6B, so we could encode every query and a quarter of the targets.
  Reciprocal-rank fusion rewards candidates that several routes agree on. The
  fit set also grew from 20k to 50k queries, which gave more hard negatives.
- **3 → 4 (−0.001): a bigger encoder didn't help.** E5-base doubled the
  embedding size and cost more GPU time, but recall and F0.5 came out slightly
  lower. We stopped scaling the encoder there.
- **Threshold tuning on the real metric.** Each run picks its probability
  threshold by maximising row-wise macro F0.5 on the held-out queries (we never
  tuned on pair F1). Because F0.5 favours precision, the threshold settled around 0.6, with
  macro precision ≈ 0.94 and macro recall ≈ 0.80.
- **No leakage.** We inject known positives into the candidate lists of the fit
  rows only, so the classifier sees every positive while training. Validation and
  test rows get nothing injected, which keeps their recall honest.

### Engineering problems
- **India was 3× slower** at inference (~30 rows/s vs 80–100 for US and France).
  India has longer records and more cross-script text. We added
  `predict --country X`, so one country can be re-run while the others' finished
  outputs are reused.
- **LightGBM:** we thought about it for speed but never ran it. Retrieval and
  feature extraction were the slow parts, and switching would have meant
  retraining, re-tuning the threshold and regenerating every country.

---

## The turning point: France was holding us back

We ran the E5 hybrid (experiment 4) on **all three countries** and submitted it.
It scored **~0.95 macro F0.5 on the public leaderboard**, and we couldn't get past that.

**Hypothesis: France is the weak part.**
- Training labels exist **only for US and India**. The XGBoost classifier and its
  0.62 threshold were never fitted or tuned on a single French example.
- French records look different: accents, legal suffixes (SARL, SAS, EURL…) and
  `rue`/`bd`/`av` street notation. Lexical features and a threshold tuned on
  India/US text don't carry over well.
- France is 259,452 of the 1.73M test queries (15%). The metric is a macro
  average over queries, so a weak France slice pulls the whole score down.

**Decision:** keep India + US exactly as they were and build a **France-only model**.

## Phase 2: France-only model (CatBoost)

With no French labels, the model had to learn from US/India data and still work
on France. So we built it around **normalisation that knows about languages but
not about countries**: accent folding, legal-suffix stripping, transliteration and
number canonicalisation. The design came out of EDA rather than embeddings
(`code/france`).

### EDA findings that shaped it
Measured on 13,825 sampled true pairs ([details](../code/france/reports/CONCLUSIONS.md)):

| Finding | Share of true pairs | Design decision |
|---|---:|---|
| Exact name only after stripping legal suffixes | 48.7% (vs 25.2% before) | keep a suffix-stripped "core name" view |
| No shared name word at all | 13.9% (22.4% in India) | address-only and character routes are required |
| Different scripts (e.g. Devanagari vs Latin) | 7.5% | native + transliterated views |
| Number "conflicts" caused by leading zeros | 7.9% → 4.9% after canonicalising | normalise numbers; keep conflicts as a soft feature |
| Glued / domain-like names | 4.0% | compact-name view |

### Heuristics vs a learned model
We measured each simple rule against real retrieved negatives before trusting it.
Exact name + address was 99.9% precise, but "strong name, conflicting number" was
only 0.85% precise. A rule list couldn't handle trade-offs like that, so we turned
every rule into a feature for a classifier.

| Model (US/India audit split) | Macro F0.5 |
|---|---:|
| Heuristic rules only | 0.765 |
| Basic similarity features | 0.866 |
| Full model without number features | 0.890 |
| Full model without script features | 0.898 |
| **Full: 95 features, CatBoost, 2 seeds** | **0.899** |

The final settings are a pair threshold of 0.67 plus a per-query gate: a query's
best score must be ≥ 0.77, otherwise it is predicted as having no match.
Candidate recall was 84.6%, which caps macro F0.5 at 0.930 for this retriever.

### Making it run on a laptop (4 GB VRAM, ~7 GB RAM)
- **10× faster inference:** one 128-query batch went from 103.6 s to 10.1 s, with
  byte-identical outputs. Our SQLite FTS5 index stored no positional data, so
  `ORDER BY rank` did a lot of work only to return zero for every score. We
  switched to the equivalent row-ID order and cached token frequencies
  ([PERFORMANCE.md](../code/france/reports/PERFORMANCE.md)).
- **Deadline mode:** we also ran this pipeline on India. To finish in time we
  measured a filter that scores only the most promising candidates
  ([DEADLINE.md](../code/france/reports/DEADLINE.md)). It skipped 62% of
  candidate scoring and lost only 0.0001 F0.5 on calibration. **France was
  scored in full, without this filter.**

---

## Phase 3: combining by country

To test the hypothesis, we kept every India and US prediction from the ~0.95
submission and replaced **only the France rows** with the new model's output:

| Countries | Rows | Source |
|---|---:|---|
| India + US | 1,473,092 | E5 hybrid + XGBoost (unchanged from the ~0.95 submission) |
| France | 259,452 | France-only CatBoost model |

[`code/merge/finalize_submission.py`](../code/merge/finalize_submission.py)
streams both outputs and swaps in the 259,452 France rows. It adds 31,396 France
matches to the candidate file, so every match is also a candidate, and checks
coverage, ID prefixes and alignment ([merge_report.json](../code/merge/merge_report.json)).

**Result: ~0.95 → ~0.98 macro F0.5 on the public leaderboard.** We hadn't touched
India or US, so the whole gain came from France, which confirmed the hypothesis.

## Lessons

1. **Find which slice of the data is losing points.** Replacing one country's
   predictions, with nothing else changed, gave our biggest leaderboard gain
   (+0.03). No encoder or classifier change came close.
2. **Measure candidate recall first.** The classifier can't do better than what
   retrieval hands it. Our biggest local jump (+0.11) came from retrieval.
3. **More retrieval routes beat a bigger encoder.** Name-only and address-only
   lexical routes helped much more than going from E5-small to E5-base.
4. **Tune for the exact metric.** Row-wise macro F0.5, with singletons, rewards a
   high threshold and a "no match" gate.
5. **Measure heuristics, then turn them into features.** Rules that looked
   obvious, such as "different street number means not a match", were wrong
   often enough to cost recall.
6. **Profile before optimising.** The 10× France speed-up came from changing one
   SQL query.
