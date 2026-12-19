# E5 hybrid approach review

The new pipeline uses the frozen multilingual encoder-only model,
`intfloat/multilingual-e5-base`, for 768-dimensional dense retrieval. It uses
`query:` and `passage:` prefixes and mean pooling with L2 normalization. This
replaces E5-small while retaining the fast lexical representation and GPU
XGBoost pair classifier.

Candidate generation unions full-corpus lexical routes (combined, name-only,
address-only, and small exact-name blocks) with E5 nearest neighbors from a
deterministic 25% target bank. Reciprocal-rank fusion rewards candidates
supported by multiple routes, and a per-source cap bounds pair scoring. The
training report measures validation candidate recall after this cap, which is
the actual recall ceiling for the downstream classifier.

The pair model is fitted on 50,000 labeled Source 1 rows, validated on a separate
10,000-row sample, and calibrated for the official row-wise macro F0.5 including
singletons. Positive target IDs are injected only into fitting rows. This gives
more hard-negative examples than the previous 20,000-row fit while avoiding the
cost of feature generation for the entire 2.2-million-row training set.

The expected benefit is richer multilingual dense retrieval combined with
complementary character, address, and semantic evidence. E5-base uses more
memory and compute than E5-small; extra dimensions do not guarantee a better
score. Compare held-out candidate recall and macro F0.5 with the saved E5-small
report before preferring this version.
