#!/usr/bin/env python3
"""
bow_setups.py - the content-deletion test for five bag-of-words set-ups.

Section 6.2 of the AISC 2027 paper says that BoW's low trusted accuracy is not
down to one choice of word counts: across five common set-ups it stays between
50.4 and 62.6. This script reproduces that range. Each set-up uses the same
five folds, the same LogisticRegression and the same training rule as the
benchmark (combined_evaluate.trivial_bow_paired): every fold's model is fitted
on the ORIGINAL calls only, then scores the held-out calls twice, as given and
with every content word deleted (trusted.strip_content_words).

    python scripts/bow_setups.py
    python scripts/bow_setups.py --csv datasets/huggingface_1600.csv

The five set-ups:
    1. TF-IDF, words only
    2. TF-IDF, words and word pairs (the paper's BoW, Tables 2, 3 and 6)
    3. TF-IDF, words and word pairs, repeated words weighted down (sublinear tf)
    4. plain counts of words and word pairs
    5. yes-no counts of words and word pairs (binary)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import combined_evaluate as C                                # noqa: E402
import trusted                                               # noqa: E402


def setups():
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    return [
        ("TF-IDF, words only",
         lambda m: TfidfVectorizer(ngram_range=(1, 1), min_df=m)),
        ("TF-IDF, words and word pairs",
         lambda m: TfidfVectorizer(ngram_range=(1, 2), min_df=m)),
        ("TF-IDF, words and word pairs, sublinear tf",
         lambda m: TfidfVectorizer(ngram_range=(1, 2), min_df=m, sublinear_tf=True)),
        ("plain counts, words and word pairs",
         lambda m: CountVectorizer(ngram_range=(1, 2), min_df=m)),
        ("yes-no counts, words and word pairs",
         lambda m: CountVectorizer(ngram_range=(1, 2), min_df=m, binary=True)),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--csv", default="datasets/huggingface_1600.csv")
    args = ap.parse_args()

    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    data = [(t, lab) for _, t, lab in C.load_combined_ids(args.csv)]
    texts = [t for t, _ in data]
    texts_s = [trusted.strip_content_words(t) for t in texts]
    y = np.array([1 if lab == "Fraud" else 0 for _, lab in data])
    _, splits = C._stratified_folds(data, 5)
    chance = max(y.mean(), 1 - y.mean())

    print("%-44s %7s %7s %7s" % ("set-up", "a_full", "a_str", "A"))
    for name, vec in setups():
        pf = np.zeros(len(y), dtype=int)
        ps = np.zeros(len(y), dtype=int)
        for tr, te in splits:
            model = make_pipeline(vec(2), LogisticRegression(max_iter=2000))
            model.fit([texts[i] for i in tr], y[tr])
            pf[te] = model.predict([texts[i] for i in te])
            ps[te] = model.predict([texts_s[i] for i in te])
        a_full = float((pf == y).mean())
        a_str = float((ps == y).mean())
        a = a_full - max(0.0, a_str - chance)
        print("%-44s %7.1f %7.1f %7.1f" % (name, 100 * a_full, 100 * a_str, 100 * a))


if __name__ == "__main__":
    main()
