"""Balanced batch training loop using imbalanced-learn generators.

This module wraps the BalancedBatchGenerator from imbalanced-learn with
a simple trainer interface that handles generator creation, model
training, and optional baseline comparison.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
from imblearn.keras import BalancedBatchGenerator

logger = logging.getLogger(__name__)


class BalancedTrainer:
    """Train a Keras model using balanced mini-batches.

    Uses imbalanced-learn's BalancedBatchGenerator to produce class-balanced
    batches during training via RandomUnderSampler. This ensures equal class
    representation in every gradient update.

    Args:
        model: A compiled Keras model.
        batch_size: Number of samples per balanced mini-batch.
        epochs: Number of training epochs.
        random_state: Seed for the balanced batch generator.
        verbose: Keras training verbosity level.

    Example:
        >>> trainer = BalancedTrainer(model, batch_size=256, epochs=10)
        >>> history = trainer.fit(X_train, y_train)
    """

    def __init__(
        self,
        model: Any,
        batch_size: int = 256,
        epochs: int = 10,
        random_state: int = 42,
        verbose: int = 1,
    ):
        self.model = model
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        self.verbose = verbose
        self.history = None
        self.generator = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        sampler: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Train the model using balanced mini-batches.

        Creates a BalancedBatchGenerator that internally applies
        RandomUnderSampler (or a custom sampler) to balance each batch,
        then trains the model using model.fit().

        Args:
            X_train: Training features as a dense NumPy array.
            y_train: Training labels.
            sampler: Optional custom sampler with a ``sample_indices_``
                attribute. Defaults to RandomUnderSampler.

        Returns:
            Dictionary with training history (loss, metrics per epoch).
        """
        logger.info(
            "Creating BalancedBatchGenerator: batch_size=%d, random_state=%d",
            self.batch_size,
            self.random_state,
        )

        generator_kwargs = {
            "batch_size": self.batch_size,
            "random_state": self.random_state,
        }
        if sampler is not None:
            generator_kwargs["sampler"] = sampler

        self.generator = BalancedBatchGenerator(
            X_train, y_train, **generator_kwargs
        )

        steps_per_epoch = len(self.generator)
        logger.info(
            "Training for %d epochs, %d steps/epoch (%d balanced samples/epoch)",
            self.epochs,
            steps_per_epoch,
            steps_per_epoch * self.batch_size,
        )

        self.history = self.model.fit(
            self.generator,
            epochs=self.epochs,
            verbose=self.verbose,
        )

        return self.history.history

    def fit_baseline(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> Dict[str, Any]:
        """Train the same model architecture without balanced batches.

        Useful for comparing performance against the balanced approach.

        Args:
            X_train: Training features.
            y_train: Training labels.

        Returns:
            Dictionary with training history.
        """
        logger.info(
            "Training baseline (imbalanced) model for %d epochs", self.epochs
        )

        history = self.model.fit(
            X_train,
            y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=self.verbose,
        )

        return history.history
