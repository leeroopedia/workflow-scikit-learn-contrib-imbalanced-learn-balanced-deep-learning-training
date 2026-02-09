#!/usr/bin/env python3
"""Train on a CSV dataset with mixed numerical and categorical features.

Demonstrates the full pipeline with ColumnTransformer preprocessing
and balanced batch training on real-world tabular data.

Usage:
    python scripts/train_csv.py --csv data/train.csv --target target
    python scripts/train_csv.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_csv_dataset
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
        "--csv",
        type=str,
        required=True,
        help="Path to the input CSV file",
    )
    parser.add_argument(
        "--target",
        type=str,
        required=True,
        help="Name of the target column",
    )
    parser.add_argument(
        "--id-column",
        type=str,
        default=None,
        help="Name of the ID column to drop (optional)",
    )
    parser.add_argument(
        "--numerical-columns",
        nargs="+",
        default=None,
        help="Names of numerical feature columns",
    )
    parser.add_argument(
        "--categorical-columns",
        nargs="+",
        default=None,
        help="Names of categorical feature columns",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    logger.info("=" * 60)
    logger.info("Balanced Deep Learning Training (CSV)")
    logger.info("=" * 60)

    # Load CSV data
    X_train, X_test, y_train, y_test = load_csv_dataset(
        filepath=args.csv,
        target_column=args.target,
        id_column=args.id_column,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
    )

    # Build preprocessor
    preprocessor = build_preprocessor(
        numerical_columns=args.numerical_columns,
        categorical_columns=args.categorical_columns,
    )
    X_train_proc, X_test_proc = preprocess_splits(
        preprocessor, X_train, X_test
    )

    # Build model
    model_cfg = cfg["model"]
    model = build_model(
        n_features=X_train_proc.shape[1],
        hidden_layers=model_cfg["hidden_layers"],
        dropout_rate=model_cfg["dropout_rate"],
        use_batch_norm=model_cfg["use_batch_norm"],
        optimizer=cfg["training"]["optimizer"],
        loss=cfg["training"]["loss"],
    )

    # Train with balanced batches
    train_cfg = cfg["training"]
    trainer = BalancedTrainer(
        model=model,
        batch_size=train_cfg["batch_size"],
        epochs=train_cfg["epochs"],
        random_state=train_cfg["random_state"],
        verbose=train_cfg["verbose"],
    )
    trainer.fit(X_train_proc, y_train)

    # Evaluate
    from sklearn.metrics import roc_auc_score

    y_pred = model.predict(X_test_proc, batch_size=1000)
    roc_auc = roc_auc_score(y_test, y_pred)

    logger.info("=" * 60)
    logger.info("Results: ROC-AUC = %.4f", roc_auc)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
