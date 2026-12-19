# Software and license references

These are software-documentation references, not external business data. No
business identity lookup or outside dataset is used by the pipeline.

- CatBoost: Apache 2.0. [Repository and license](https://github.com/catboost/catboost).
  [GPU memory controls](https://catboost.ai/docs/en/references/training-parameters/performance).
  The selected learned model is a small boosted-tree model; no pretrained encoder is used.
- RapidFuzz: MIT. [License](https://rapidfuzz.github.io/RapidFuzz/License.html).
- AnyAscii: ISC. [Project](https://github.com/anyascii/anyascii).
  Unicode transliteration tables are software normalization, not business records.
- SQLite: public domain. [FTS5 implementation and query documentation](https://www.sqlite.org/fts5.html).
- NumPy, pandas, scikit-learn and SciPy: BSD-family licenses; PyArrow: Apache 2.0.
  See the installed package license notices for full dependency terms.

The initial descriptive EDA used Unidecode 1.4.0. The final pipeline uses AnyAscii
0.3.3 instead; the final-normalization EDA is reported separately. Unidecode is not
required or distributed in the submission package.
