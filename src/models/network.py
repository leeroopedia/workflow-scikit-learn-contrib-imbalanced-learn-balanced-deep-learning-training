"""Keras Sequential model builder for binary classification.

Constructs a feed-forward neural network with configurable hidden
layers, dropout, and batch normalization. Designed for tabular
imbalanced classification tasks.
"""

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)


def build_model(
    n_features: int,
    hidden_layers: Optional[List[int]] = None,
    dropout_rate: float = 0.3,
    use_batch_norm: bool = True,
    activation: str = "relu",
    kernel_initializer: str = "glorot_normal",
    optimizer: str = "adam",
    learning_rate: Optional[float] = None,
    loss: str = "binary_crossentropy",
):
    """Build and compile a Keras Sequential model for binary classification.

    Args:
        n_features: Number of input features (determines input layer size).
        hidden_layers: List of hidden layer widths. Defaults to [128, 64, 32].
        dropout_rate: Dropout probability after each hidden layer.
        use_batch_norm: Whether to apply BatchNormalization after each Dense layer.
        activation: Activation function for hidden layers.
        kernel_initializer: Weight initialization strategy.
        optimizer: Optimizer name or instance.
        learning_rate: If set, overrides the optimizer's default learning rate.
        loss: Loss function name.

    Returns:
        A compiled keras.Sequential model.

    Example:
        >>> model = build_model(n_features=20, hidden_layers=[64, 32])
        >>> model.summary()
    """
    import tensorflow as tf
    from tensorflow.keras.layers import (
        Activation,
        BatchNormalization,
        Dense,
        Dropout,
    )
    from tensorflow.keras.models import Sequential

    if hidden_layers is None:
        hidden_layers = [128, 64, 32]

    model = Sequential()

    # First hidden layer with explicit input shape
    model.add(
        Dense(
            hidden_layers[0],
            input_shape=(n_features,),
            kernel_initializer=kernel_initializer,
        )
    )
    if use_batch_norm:
        model.add(BatchNormalization())
    model.add(Activation(activation))
    model.add(Dropout(dropout_rate))

    # Subsequent hidden layers
    for units in hidden_layers[1:]:
        model.add(
            Dense(
                units,
                kernel_initializer=kernel_initializer,
                use_bias=not use_batch_norm,
            )
        )
        if use_batch_norm:
            model.add(BatchNormalization())
        model.add(Activation(activation))
        model.add(Dropout(dropout_rate))

    # Output layer for binary classification
    model.add(Dense(1, activation="sigmoid"))

    # Configure optimizer with optional learning rate
    if learning_rate is not None:
        opt = tf.keras.optimizers.get(
            {"class_name": optimizer, "config": {"learning_rate": learning_rate}}
        )
    else:
        opt = optimizer

    model.compile(loss=loss, optimizer=opt, metrics=["accuracy"])

    logger.info(
        "Model built: %d layers, %d parameters",
        len(model.layers),
        model.count_params(),
    )
    return model
