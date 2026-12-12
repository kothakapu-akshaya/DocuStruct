"""TF-IDF feature extraction and candidate model definitions."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from app.services.classification.normalize import normalize_for_classification

# Default feature configuration. Word n-grams capture field vocabulary; the
# character n-grams make the model resilient to OCR substitutions, splits and
# missing punctuation.
WORD_NGRAM_RANGE = (1, 2)
CHAR_NGRAM_RANGE = (3, 5)
MIN_DF = 2
MAX_FEATURES_WORD = 60_000
MAX_FEATURES_CHAR = 80_000


@dataclass(frozen=True)
class FeatureConfig:
    word_ngram_range: tuple[int, int] = WORD_NGRAM_RANGE
    char_ngram_range: tuple[int, int] = CHAR_NGRAM_RANGE
    min_df: int = MIN_DF
    max_features_word: int = MAX_FEATURES_WORD
    max_features_char: int = MAX_FEATURES_CHAR
    sublinear_tf: bool = True
    use_char: bool = True


class TextNormalizer(BaseEstimator, TransformerMixin):
    """Deterministic text normaliser usable inside a scikit-learn pipeline."""

    def fit(self, X: list[str], y=None) -> "TextNormalizer":
        return self

    def transform(self, X: list[str]) -> list[str]:
        return [normalize_for_classification(text) for text in X]


def build_features(config: FeatureConfig = FeatureConfig()) -> FeatureUnion:
    """Build the word + character TF-IDF feature union."""

    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=config.word_ngram_range,
        min_df=config.min_df,
        max_features=config.max_features_word,
        sublinear_tf=config.sublinear_tf,
        strip_accents="unicode",
        lowercase=False,  # normalisation is explicit and testable
        token_pattern=r"(?u)\b\w[\w'-]*\b",
    )
    transformers = [("word_tfidf", word)]
    if config.use_char:
        char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=config.char_ngram_range,
            min_df=config.min_df,
            max_features=config.max_features_char,
            sublinear_tf=config.sublinear_tf,
            lowercase=False,
        )
        transformers.append(("char_tfidf", char))
    return FeatureUnion(transformers)


def build_pipeline(
    algorithm: str,
    *,
    seed: int,
    hyperparameter: float | None = None,
    config: FeatureConfig = FeatureConfig(),
) -> Pipeline:
    """Return a full, unfitted scikit-learn pipeline for ``algorithm``.

    Every candidate used for selection exposes ``predict_proba``. The linear
    SVM is wrapped in sigmoid calibration; its raw decision scores are never
    reported as probabilities.
    """

    if algorithm == "naive_bayes":
        alpha = 0.3 if hyperparameter is None else hyperparameter
        estimator = MultinomialNB(alpha=alpha)
    elif algorithm == "logistic_regression":
        c_value = 4.0 if hyperparameter is None else hyperparameter
        estimator = LogisticRegression(
            alpha=1.0 / c_value,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=2000,
            random_state=seed,
        )
    elif algorithm == "linear_svm":
        c_value = 0.5 if hyperparameter is None else hyperparameter
        base = LinearSVC(
            C=c_value,
            class_weight="balanced",
            dual="auto",
            max_iter=5000,
            random_state=seed,
        )
        estimator = CalibratedClassifierCV(
            estimator=OneVsRestClassifier(base),
            method="sigmoid",
            cv=3,
            n_jobs=1,
        )
    else:
        raise ValueError(f"unknown algorithm {algorithm!r}")

    return Pipeline(
        steps=[
            ("normalise", TextNormalizer()),
            ("features", build_features(config)),
            ("classifier", estimator),
        ]
    )


CANDIDATE_GRID: dict[str, tuple[float, ...]] = {
    "naive_bayes": (0.1, 0.3, 1.0),
    "logistic_regression": (0.5, 1.0, 4.0),
    "linear_svm": (0.25, 0.5, 1.0),
}
