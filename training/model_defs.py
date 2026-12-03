"""
training/model_defs.py
----------------------
The four candidate models, their (small) hyper-parameter grids, and the TF-IDF
settings. Shared by train_models.py and evaluate_generalization.py so both
build identical pipelines.

TF-IDF in one sentence: each article becomes a vector with one number per
vocabulary word = (how often the word appears in THIS article, log-damped) x
(how rare the word is across ALL training articles). Words that are frequent in
this article but rare overall get big weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from data_utils import RANDOM_SEED

# One shared feature extractor for every model, so the comparison is fair.
TFIDF_PARAMS = dict(
    max_features=30000,    # keep the 30k most frequent words (keeps the model small)
    min_df=3,              # ignore words appearing in fewer than 3 articles
    sublinear_tf=True,     # 1 + log(tf): repeating a word 50x is not 50x as important
    stop_words="english",  # drop 'the', 'and', ... (documented choice)
    lowercase=True,
    dtype=np.float32,      # half the memory of float64
)


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(**TFIDF_PARAMS)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    slug: str
    factory: Callable[[dict], object]
    grid: tuple            # tuple of parameter dicts to compare with cross-validation
    description: str


def get_specs(smoke: bool = False):
    rf_trees = 30 if smoke else 100
    return [
        ModelSpec(
            "Logistic Regression", "logistic_regression",
            lambda p: LogisticRegression(solver="liblinear", max_iter=1000,
                                         random_state=RANDOM_SEED, **p),
            ({"C": 1.0}, {"C": 5.0}, {"C": 25.0}),
            "Linear model; weights show which words push toward Real or Fake. "
            "C = inverse regularisation strength (larger C = fits training data harder)."),
        ModelSpec(
            "Multinomial Naive Bayes", "multinomial_naive_bayes",
            lambda p: MultinomialNB(**p),
            ({"alpha": 0.05}, {"alpha": 0.2}, {"alpha": 1.0}),
            "Probabilistic word-count model; very small and fast. "
            "alpha = smoothing for unseen words."),
        ModelSpec(
            "Linear SVM", "linear_svm",
            lambda p: LinearSVC(dual="auto", max_iter=5000, random_state=RANDOM_SEED, **p),
            ({"C": 0.1}, {"C": 0.5}, {"C": 2.0}),
            "Finds the widest-margin separating hyperplane. No probabilities: it "
            "outputs a distance-to-boundary score, which is NOT a probability."),
        ModelSpec(
            "Random Forest", "random_forest",
            lambda p: RandomForestClassifier(n_estimators=rf_trees, min_samples_leaf=3,
                                             max_features="sqrt", n_jobs=-1,
                                             random_state=RANDOM_SEED, **p),
            ({},),  # not tuned: too slow/large for a free-tier deployment
            f"{rf_trees} decision trees voting; usually much larger and slower than the "
            "linear models, so only one configuration is tried."),
    ]


def get_spec(name: str, smoke: bool = False) -> ModelSpec:
    for spec in get_specs(smoke):
        if spec.name == name:
            return spec
    raise KeyError(f"Unknown model name: {name}")


def build_pipeline(name: str, params: dict, smoke: bool = False) -> Pipeline:
    """Unfitted Pipeline: TF-IDF -> classifier. Fitting it on training text fits
    the vectorizer on training text ONLY (no leakage)."""
    spec = get_spec(name, smoke)
    return Pipeline([("tfidf", make_vectorizer()), ("clf", spec.factory(dict(params)))])
