#!/usr/bin/env python3
"""Compare balanced vs. imbalanced training strategies.

Trains two identical neural networks on the same imbalanced dataset:
one with standard (imbalanced) mini-batches and one with balanced
mini-batches from BalancedBatchGenerator, then compares ROC-AUC scores.

Usage:
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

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
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=3,
        help="Number of cross-validation folds (default: 3)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    logger.info("=" * 60)
    logger.info("Balanced vs. Imbalanced Training Comparison")
    logger.info("=" * 60)

    # Generate dataset
    data_cfg = cfg["data"]
    X_train_full, _, y_train_full, _ = load_synthetic_imbalanced(
        n_samples=data_cfg["n_samples"],
        n_features=data_cfg["n_features"],
        n_informative=data_cfg["n_informative"],
        majority_fraction=data_cfg["majority_fraction"],
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
    )

    preprocessor = build_preprocessor()
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)

    balanced_scores = []
    imbalanced_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_full, y_train_full)):
        logger.info("--- Fold %d/%d ---", fold + 1, args.folds)

        X_tr = X_train_full[train_idx]
        y_tr = y_train_full[train_idx]
        X_val = X_train_full[val_idx]
        y_val = y_train_full[val_idx]

        X_tr_proc, X_val_proc = preprocess_splits(preprocessor, X_tr, X_val)
        model_cfg = cfg["model"]
        train_cfg = cfg["training"]

        # --- Balanced training ---
        model_balanced = build_model(
            n_features=X_tr_proc.shape[1],
            hidden_layers=model_cfg["hidden_layers"],
            dropout_rate=model_cfg["dropout_rate"],
            use_batch_norm=model_cfg["use_batch_norm"],
            optimizer=train_cfg["optimizer"],
            loss=train_cfg["loss"],
        )
        trainer = BalancedTrainer(
            model=model_balanced,
            batch_size=train_cfg["batch_size"],
            epochs=train_cfg["epochs"],
            random_state=train_cfg["random_state"],
            verbose=0,
        )
        trainer.fit(X_tr_proc, y_tr)
        y_pred_bal = model_balanced.predict(X_val_proc, batch_size=1000)
        auc_bal = roc_auc_score(y_val, y_pred_bal)
        balanced_scores.append(auc_bal)

        # --- Imbalanced (standard) training ---
        model_imbalanced = build_model(
            n_features=X_tr_proc.shape[1],
            hidden_layers=model_cfg["hidden_layers"],
            dropout_rate=model_cfg["dropout_rate"],
            use_batch_norm=model_cfg["use_batch_norm"],
            optimizer=train_cfg["optimizer"],
            loss=train_cfg["loss"],
        )
        model_imbalanced.fit(
            X_tr_proc,
            y_tr,
            epochs=train_cfg["epochs"],
            batch_size=train_cfg["batch_size"],
            verbose=0,
        )
        y_pred_imb = model_imbalanced.predict(X_val_proc, batch_size=1000)
        auc_imb = roc_auc_score(y_val, y_pred_imb)
        imbalanced_scores.append(auc_imb)

        logger.info(
            "  Balanced ROC-AUC: %.4f | Imbalanced ROC-AUC: %.4f",
            auc_bal,
            auc_imb,
        )

    logger.info("=" * 60)
    logger.info("Summary over %d folds:", args.folds)
    logger.info(
        "  Balanced   - Mean ROC-AUC: %.4f (+/- %.4f)",
        np.mean(balanced_scores),
        np.std(balanced_scores),
    )
    logger.info(
        "  Imbalanced - Mean ROC-AUC: %.4f (+/- %.4f)",
        np.mean(imbalanced_scores),
        np.std(imbalanced_scores),
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
