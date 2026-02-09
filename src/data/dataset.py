"""Dataset loading utilities for imbalanced classification tasks.

Provides functions to generate synthetic imbalanced datasets or load
tabular data from CSV files. These datasets are used as input for the
balanced deep learning training workflow.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def load_synthetic_imbalanced(
    n_samples: int = 10000,
    n_features: int = 20,
    n_informative: int = 10,
    majority_fraction: float = 0.9,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic binary imbalanced classification dataset.

    Uses sklearn's make_classification with controlled class weights
    to produce an imbalanced dataset, then splits into train/test.

    Args:
        n_samples: Total number of samples to generate.
        n_features: Total number of features.
        n_informative: Number of informative features.
        majority_fraction: Proportion of the majority class (0.5 to 1.0).
        test_size: Fraction of data reserved for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test) as NumPy arrays.

    Example:
        >>> X_train, X_test, y_train, y_test = load_synthetic_imbalanced(
        ...     n_samples=1000, majority_fraction=0.9
        ... )
        >>> print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    """
    weights = [majority_fraction, 1.0 - majority_fraction]

    logger.info(
        "Generating synthetic dataset: %d samples, %d features, "
        "class weights=%s",
        n_samples,
        n_features,
        weights,
    )

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=2,
        n_clusters_per_class=1,
        weights=weights,
        flip_y=0.01,
        random_state=random_state,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    unique, counts = np.unique(y_train, return_counts=True)
    class_dist = dict(zip(unique, counts))
    logger.info("Training class distribution: %s", class_dist)

    return X_train, X_test, y_train, y_test


def load_csv_dataset(
    filepath: str,
    target_column: str,
    id_column: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Load a CSV file and split into train/test sets.

    Args:
        filepath: Path to the CSV file.
        target_column: Name of the target/label column.
        id_column: Optional ID column to drop from features.
        test_size: Fraction of data reserved for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test). X values are
        DataFrames (for use with ColumnTransformer), y values are arrays.
    """
    logger.info("Loading dataset from %s", filepath)
    df = pd.read_csv(filepath)

    y = df[target_column].values
    X = df.drop(columns=[target_column])

    if id_column and id_column in X.columns:
        X = X.drop(columns=[id_column])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    unique, counts = np.unique(y_train, return_counts=True)
    class_dist = dict(zip(unique, counts))
    logger.info("Training class distribution: %s", class_dist)

    return X_train, X_test, y_train, y_test
