"""Text normalisation and feature-pipeline tests."""

from __future__ import annotations

import pytest

from app.services.classification.features import (
    FeatureConfig,
    TextNormalizer,
    build_features,
    build_pipeline,
)
from app.services.classification.normalize import (
    is_meaningful_text,
    normalize_for_classification,
)


def test_normalisation_folds_case_and_whitespace() -> None:
    assert (
        normalize_for_classification("  INVOICE\tNo:\u00a0 42 \n Total   10.00  ")
        == "invoice no: 42 total 10.00"
    )


def test_normalisation_handles_unicode_variants() -> None:
    text = "Ｃｕｒｌｙ “quotes” and — dashes — and ﬁ ligature"
    result = normalize_for_classification(text)
    assert result == 'curly "quotes" and - dashes - and fi ligature'


def test_normalisation_preserves_digits_currency_and_identifiers() -> None:
    text = "Total Due: $1,240.50 | INV-2026-0042 | ₦£€"
    result = normalize_for_classification(text)
    assert "1,240.50" in result
    assert "inv-2026-0042" in result
    assert "$" in result and "₦" in result and "£" in result and "€" in result


def test_normalisation_rejects_non_text() -> None:
    with pytest.raises(TypeError):
        normalize_for_classification(123)  # type: ignore[arg-type]


def test_meaningful_text_detection() -> None:
    assert is_meaningful_text("Invoice 123 total 45.00")
    assert not is_meaningful_text("")
    assert not is_meaningful_text("... --- !!!")
    assert not is_meaningful_text("ab")


def test_normalizer_works_inside_pipeline() -> None:
    normaliser = TextNormalizer()
    assert normaliser.fit(["x"]).transform(["  HELLO\nWORLD  "]) == ["hello world"]


def test_feature_union_contains_word_and_character_ngrams() -> None:
    features = build_features()
    names = dict(features.transformer_list)
    assert set(names) == {"word_tfidf", "char_tfidf"}
    assert names["word_tfidf"].ngram_range == (1, 2)
    assert names["char_tfidf"].ngram_range == (3, 5)
    assert names["char_tfidf"].analyzer == "char_wb"


def test_word_only_feature_option() -> None:
    features = build_features(FeatureConfig(use_char=False))
    assert set(dict(features.transformer_list)) == {"word_tfidf"}


@pytest.mark.parametrize(
    "algorithm,hyperparameter",
    [("naive_bayes", 0.3), ("logistic_regression", 1.0), ("linear_svm", 0.5)],
)
def test_every_candidate_pipeline_exposes_probabilities(
    algorithm: str, hyperparameter: float
) -> None:
    pipeline = build_pipeline(algorithm, seed=1, hyperparameter=hyperparameter)
    assert hasattr(pipeline, "predict")
    classifier = pipeline.named_steps["classifier"]
    assert hasattr(classifier, "predict_proba")
