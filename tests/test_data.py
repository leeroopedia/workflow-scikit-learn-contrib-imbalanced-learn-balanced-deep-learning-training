"""Tests for data loading and preprocessing modules."""

import numpy as np
import pytest

from src.data.dataset import load_synthetic_imbalanced
from src.data.preprocessing import build_preprocessor, preprocess_splits


def test_synthetic_dataset_shapes():
    """Verify that the synthetic dataset has the expected shapes."""
    X_train, X_test, y_train, y_test = load_synthetic_imbalanced(
        n_samples=1000,
        n_features=10,
        n_informative=5,
        majority_fraction=0.8,
        test_size=0.2,
        random_state=0,
    )
    assert X_train.shape[0] == 800
    assert X_test.shape[0] == 200
    assert X_train.shape[1] == 10
    assert y_train.shape[0] == 800
    assert y_test.shape[0] == 200


def test_synthetic_dataset_imbalance():
    """Verify that the synthetic dataset is actually imbalanced."""
    _, _, y_train, _ = load_synthetic_imbalanced(
        n_samples=2000,
        majority_fraction=0.9,
        random_state=42,
    )
    unique, counts = np.unique(y_train, return_counts=True)
    ratio = counts.min() / counts.max()
    # The minority class should be significantly smaller
    assert ratio < 0.3


def test_preprocessor_default():
    """Verify the default preprocessor scales all features."""
    preprocessor = build_preprocessor()
    X = np.random.RandomState(0).randn(100, 5)
    X_proc = preprocessor.fit_transform(X)
    # Should be roughly zero-mean after scaling
    assert abs(X_proc.mean()) < 0.2


def test_preprocess_splits():
    """Verify that preprocess_splits returns dense float32 arrays."""
    preprocessor = build_preprocessor()
    X_train = np.random.RandomState(0).randn(100, 5)
    X_test = np.random.RandomState(1).randn(20, 5)
    X_tr_proc, X_te_proc = preprocess_splits(preprocessor, X_train, X_test)
    assert X_tr_proc.dtype == np.float32
    assert X_te_proc.dtype == np.float32
    assert X_tr_proc.shape == (100, 5)
    assert X_te_proc.shape == (20, 5)
