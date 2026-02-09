"""Feature preprocessing pipelines for tabular data.

Builds sklearn ColumnTransformer pipelines that handle numerical
scaling and categorical encoding, preparing raw features for neural
network input.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


def build_preprocessor(
    numerical_columns: Optional[List[str]] = None,
    categorical_columns: Optional[List[str]] = None,
) -> ColumnTransformer:
    """Build a ColumnTransformer for mixed numerical/categorical data.

    Creates a preprocessing pipeline that:
    - Scales numerical features with StandardScaler
    - Imputes missing values and one-hot encodes categorical features

    Args:
        numerical_columns: List of numerical column names. If None,
            returns a simple StandardScaler-based transformer.
        categorical_columns: List of categorical column names.

    Returns:
        A fitted-ready ColumnTransformer instance.

    Example:
        >>> preprocessor = build_preprocessor(
        ...     numerical_columns=["age", "income"],
        ...     categorical_columns=["gender", "region"]
        ... )
    """
    transformers = []

    if numerical_columns:
        numerical_pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
        )
        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )
        logger.info(
            "Numerical pipeline: %d columns", len(numerical_columns)
        )

    if categorical_columns:
        categorical_pipeline = make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(categories="auto", handle_unknown="ignore", sparse_output=False),
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )
        logger.info(
            "Categorical pipeline: %d columns", len(categorical_columns)
        )

    if not transformers:
        # Fallback: scale all columns numerically
        logger.info("No column lists provided; applying StandardScaler to all features")
        return ColumnTransformer(
            [("scale_all", StandardScaler(), slice(None))],
            remainder="drop",
        )

    return ColumnTransformer(transformers, remainder="drop")


def preprocess_splits(
    preprocessor: ColumnTransformer,
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit the preprocessor on training data and transform both splits.

    Ensures dense output arrays suitable for the Keras batch generator.

    Args:
        preprocessor: A ColumnTransformer instance.
        X_train: Training features.
        X_test: Test features.

    Returns:
        Tuple of (X_train_processed, X_test_processed) as dense arrays.
    """
    logger.info("Fitting preprocessor on training data...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Ensure dense arrays for Keras compatibility
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    X_train_processed = np.asarray(X_train_processed, dtype=np.float32)
    X_test_processed = np.asarray(X_test_processed, dtype=np.float32)

    logger.info(
        "Preprocessed shapes: train=%s, test=%s",
        X_train_processed.shape,
        X_test_processed.shape,
    )
    return X_train_processed, X_test_processed
