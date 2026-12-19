# E5 hybrid approach review

For dense retrieval we use the frozen multilingual encoder
`intfloat/multilingual-e5-base` (768 dimensions), with `query:` and `passage:`
prefixes and mean pooling plus L2 normalization. It replaced E5-small. We kept
the fast lexical representation and the GPU XGBoost pair classifier.

Candidate generation takes the union of the full-corpus lexical routes
(combined, name-only, address-only, and small exact-name blocks) and the E5
nearest neighbors from a deterministic 25% target bank. Reciprocal-rank fusion
rewards candidates that several routes agree on, and a per-source cap bounds
pair scoring. The training report measures validation candidate recall after
the cap, because that is the recall ceiling for the classifier.

We fit the pair model on 50,000 labeled Source 1 rows, validate on a separate
10,000-row sample, and tune it for the official row-wise macro F0.5, singletons
included. Positive target IDs are injected only into fitting rows. Compared with
our earlier 20,000-row fit, this gives more hard negatives without paying for
feature generation on the full 2.2-million-row training set.

We expected richer multilingual retrieval to add to the character, address, and
semantic evidence. E5-base needs more memory and compute than E5-small, and
more dimensions don't guarantee a better score. The real test is held-out
candidate recall and macro F0.5 against the saved E5-small report; see
`docs/india_us_results.md` for the numbers.
