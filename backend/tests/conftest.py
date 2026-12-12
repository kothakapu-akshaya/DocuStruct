"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client() -> TestClient:
    """Return a test client bound to a fresh application instance."""

    return TestClient(create_app())


@pytest.fixture(scope="session")
def trained_classification_model(tmp_path_factory: pytest.TempPathFactory):
    """Train one small but genuine model and persist it for all test modules.

    CI must not train the full dataset. Four documents per family and a single
    logistic-regression configuration keep this fixture fast while still
    exercising real fitting, validation, test evaluation and serialization.
    """

    from app.services.classification.dataset import build_dataset
    from app.services.classification.features import FeatureConfig
    from app.services.classification.training import (
        save_training_result,
        train_and_select,
    )

    dataset = build_dataset(per_family=6)
    result = train_and_select(
        dataset=dataset,
        feature_config=FeatureConfig(min_df=1, max_features_word=20_000, max_features_char=30_000),
        candidate_grid={"logistic_regression": (1.0,)},
    )
    directory: Path = tmp_path_factory.mktemp("classification-model")
    save_training_result(result, directory)
    return directory, result, dataset
