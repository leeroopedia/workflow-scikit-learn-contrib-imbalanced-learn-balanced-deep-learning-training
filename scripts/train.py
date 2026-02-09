#!/usr/bin/env python3
"""Train a Keras neural network on imbalanced data using balanced mini-batches.

This script demonstrates the full workflow:
1. Generate or load an imbalanced dataset
2. Preprocess features (scaling)
3. Build a Keras Sequential model
4. Train with BalancedBatchGenerator (balanced mini-batches)
5. Evaluate with ROC-AUC on the original imbalanced test set

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_synthetic_imbalanced
from src.data.preprocessing import build_preprocessor, preprocess_splits
from src.models.network import build_model
from src.training.trainer import BalancedTrainer
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size for balanced generator",
    )
    args = parser.parse_args()

    # --- Load configuration ---
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size

    logger.info("=" * 60)
    logger.info("Balanced Deep Learning Training")
    logger.info("=" * 60)

    # --- Step 1: Data Loading ---
    logger.info("Step 1: Loading imbalanced dataset...")
    data_cfg = cfg["data"]
    X_train, X_test, y_train, y_test = load_synthetic_imbalanced(
        n_samples=data_cfg["n_samples"],
        n_features=data_cfg["n_features"],
        n_informative=data_cfg["n_informative"],
        majority_fraction=data_cfg["majority_fraction"],
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
    )

    # --- Step 2: Preprocessing ---
    logger.info("Step 2: Preprocessing features...")
    preprocessor = build_preprocessor()
    X_train_proc, X_test_proc = preprocess_splits(
        preprocessor, X_train, X_test
    )

    # --- Step 3: Build Model ---
    logger.info("Step 3: Building neural network...")
    model_cfg = cfg["model"]
    model = build_model(
        n_features=X_train_proc.shape[1],
        hidden_layers=model_cfg["hidden_layers"],
        dropout_rate=model_cfg["dropout_rate"],
        use_batch_norm=model_cfg["use_batch_norm"],
        activation=model_cfg["activation"],
        kernel_initializer=model_cfg["kernel_initializer"],
        optimizer=cfg["training"]["optimizer"],
        learning_rate=cfg["training"]["learning_rate"],
        loss=cfg["training"]["loss"],
    )

    # --- Step 4: Balanced Training ---
    logger.info("Step 4: Training with balanced mini-batches...")
    train_cfg = cfg["training"]
    trainer = BalancedTrainer(
        model=model,
        batch_size=train_cfg["batch_size"],
        epochs=train_cfg["epochs"],
        random_state=train_cfg["random_state"],
        verbose=train_cfg["verbose"],
    )
    history = trainer.fit(X_train_proc, y_train)

    # --- Step 5: Evaluation ---
    logger.info("Step 5: Evaluating on test set...")
    eval_cfg = cfg["evaluation"]

    from sklearn.metrics import roc_auc_score

    y_pred_proba = model.predict(
        X_test_proc, batch_size=eval_cfg["predict_batch_size"]
    )
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    logger.info("=" * 60)
    logger.info("Results (Balanced Training)")
    logger.info("  ROC-AUC: %.4f", roc_auc)
    logger.info("  Final training loss: %.4f", history["loss"][-1])
    logger.info("=" * 60)

    return roc_auc


if __name__ == "__main__":
    main()
