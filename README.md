# Amazon ML Challenge 2026: Business Entity Resolution

This is our team's solution to the Amazon ML Challenge 2026 entity-resolution
task. Given a Source 1 business record, find every Source 2 and Source 3 record
for the same real-world business. The data is noisy and multilingual (US, India,
France), and a record can have zero, one or many matches.

**Public leaderboard: ~0.98 macro F0.5** (combined submission)

Our final submission picks one of two pipelines for each test record, based on its country:

| Country | Test rows | Pipeline | Local validation macro F0.5 |
|---|---:|---|---:|
| India + US | 1,473,092 | [`code/india_us`](code/india_us): lexical + multilingual-E5 retrieval, XGBoost pair classifier | 0.889 (10k held-out rows) |
| France | 259,452 | [`code/france`](code/france): multi-view lexical/address retrieval, CatBoost ensemble | 0.899 (US/India audit split) |
| **Total** | **1,732,544** | [`code/merge`](code/merge): streaming merge + format checks | |

> The two local scores come from different splits, so don't compare them with
> each other or with the leaderboard. France has no labelled data: we trained its
> model on US/India labels and applied it to France as is.

## How we got here

| Step | Change | Candidate recall | Val. macro F0.5 |
|---|---|---:|---:|
| 1 | Lexical-only FAISS retrieval + XGBoost | 64.5% | 0.769 |
| 2 | + name-only / address-only / exact-name routes, Qwen3 embeddings | 86.4% | 0.880 |
| 3 | multilingual-E5-small + reciprocal-rank fusion, 50k fit rows | 88.2% | **0.890** |
| 4 | E5-base (bigger encoder): no gain | 88.1% | 0.889 |
| 5 | Submit the E5 hybrid on **all** countries | | **~0.95 leaderboard** |
| 6 | Hypothesis: France has no labels and drags the score down → build a France-only model: EDA-driven multi-view retrieval + CatBoost | 84.6% | 0.899 (US/India audit) |
| 7 | **Keep India/US, replace only the France rows** | | **~0.98 leaderboard** |

We learned two things. Retrieval recall was the bottleneck, and adding retrieval
routes helped far more than a bigger encoder. And the jump from ~0.95 to ~0.98
came entirely from replacing the France predictions; India and US didn't change.
The full story, including what didn't work, is in
**[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.

## Approach

### India + US: hybrid semantic retrieval + XGBoost
1. **Lexical retrieval:** hashed character/word vectors in FAISS indexes for
   name+address, name only and address only, plus exact-name blocks.
2. **Semantic retrieval:** frozen [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base)
   (MIT, 768-d) with `query:`/`passage:` prefixes, searched with FAISS per country and source.
3. **Reciprocal-rank fusion** of all routes, up to 48 candidates per target source.
4. **XGBoost (CUDA) pair classifier** on lexical, semantic, name/address and
   number agreement/conflict, rank and missing-field features. The threshold
   (0.62) is tuned for row-wise macro F0.5.

Details: [`code/india_us/README.md`](code/india_us/README.md), [`docs/india_us_results.md`](docs/india_us_results.md).

### France: multi-view lexical retrieval + CatBoost
1. **Several views of each record:** ASCII, legal-suffix-stripped, native script,
   transliterated, alias, compact, OCR-relaxed and consonant forms. Numbers are
   canonicalised.
2. **Disk-backed SQLite retrieval** through independent routes (rare tokens,
   address keys, trigrams, name/address intersections) plus one bounded bridge
   step, up to 64 candidates.
3. **CatBoost ensemble** (two seeds, 95 features), with a match threshold of 0.67
   and a per-reference top-score gate of 0.77.
4. We picked feature groups with ablations. The full model scores 0.899 audit F0.5,
   up from 0.765 for the heuristic baseline.

Details: [`code/france/README.md`](code/france/README.md), [`code/france/reports/`](code/france/reports).

### Merge
[`code/merge/finalize_submission.py`](code/merge/finalize_submission.py) is plain
standard-library Python that streams the files. It takes India/US rows from the
E5 pipeline and France rows from CatBoost. Along the way it checks headers, row
alignment, ID prefixes and coverage, and that every match is also in the
candidate list. [`merge_report.json`](code/merge/merge_report.json) has the
final counts: 5.4M matched edges and 27.8M candidate edges.

## Repository layout

```
code/
  india_us/      E5 + XGBoost pipeline (run.py, src/er/)
  france/        CatBoost pipeline (src/, tests/, scripts/, reports/)
    artifacts/model/   final CatBoost weights (full_42.cbm, full_2026.cbm) + thresholds
  merge/         country-routing merge script
artifacts/entity_resolution_e5_base/   trained XGBoost pair model + training report
docs/            EXPERIMENTS.md (what we tried), results write-up, per-stage training reports
```

## Reproducing

The challenge data isn't included. Download it from the challenge portal and
put it in `Data/student_resource/` (India/US pipeline) and
`code/france/dataset/student_resource/` (France pipeline).

```bash
# India + US
python -m venv .venv && source .venv/bin/activate
pip install -r code/india_us/requirements.txt
python code/india_us/run.py doctor
python code/india_us/run.py all --fit-rows 50000 --validation-rows 10000

# France (run from its folder; see its README for the full train/predict steps)
cd code/france && pip install -r requirements.txt && python -m pytest tests
```

Then copy the outputs into `code/merge/inputs/` as `current_matching_results.tsv`
and `current_candidate_pairs.tsv` (India/US) and `france_heuristic_predictions.tsv`
(the France pipeline's `output/france_comparison.tsv`; despite the name, these are CatBoost matches). Run `python3 code/merge/finalize_submission.py`. The submission
files are written to `code/merge/output/`.

## Hardware
- India/US: RTX 4060 (CUDA XGBoost, E5 encoding)
- France: RTX 3050 Laptop (4 GB VRAM) with about 7 GB RAM, which is why France ran as a separate CPU/SQLite job.

## Note: 
Kindly take note that our experimentations were limited by the compute available to us.

## Licence
Code: MIT ([LICENSE](LICENSE)). Models used: multilingual-E5 (MIT), XGBoost and CatBoost (Apache 2.0).
See [`code/france/THIRD_PARTY.md`](code/france/THIRD_PARTY.md).
