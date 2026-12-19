# Software and license references

These links point to software documentation. The pipeline uses no business identity
lookup or outside dataset.

- CatBoost: Apache 2.0. [Repository and license](https://github.com/catboost/catboost).
  [GPU memory controls](https://catboost.ai/docs/en/references/training-parameters/performance).
  The selected learned model is a small boosted-tree model; we use no pretrained encoder.
- RapidFuzz: MIT. [License](https://rapidfuzz.github.io/RapidFuzz/License.html).
- AnyAscii: ISC. [Project](https://github.com/anyascii/anyascii).
  Its Unicode transliteration tables are software normalization data, not business records.
- SQLite: public domain. [FTS5 implementation and query documentation](https://www.sqlite.org/fts5.html).
- NumPy, pandas, scikit-learn and SciPy: BSD-family licenses; PyArrow: Apache 2.0.
  The installed package license notices have the full dependency terms.

Our first descriptive EDA used Unidecode 1.4.0. The final pipeline uses AnyAscii
0.3.3 instead, and the final-normalization EDA is reported separately. Unidecode is
not needed for, or shipped in, the submission package.
