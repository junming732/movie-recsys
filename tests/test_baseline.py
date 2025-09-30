"""
Unit tests for baseline MF model.
"""

from src.models.baseline_mf import train_baseline


def test_train_baseline():
    model = train_baseline(n_components=10)
    # Check model is fitted
    assert model is not None
    assert hasattr(model, "components_")
    # Components shape should match n_components
    assert model.components_.shape[0] == 10
