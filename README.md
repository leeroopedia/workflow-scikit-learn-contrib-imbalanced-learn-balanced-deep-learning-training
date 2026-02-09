# Balanced Deep Learning Training

> Train Keras neural networks on imbalanced datasets using balanced mini-batch generators from imbalanced-learn.

## Overview

### What is this?

A workflow for training deep learning models on datasets where one class heavily outnumbers another (e.g., fraud detection with 99% normal transactions). Instead of feeding the model unbalanced data where it mostly sees the majority class, this approach generates balanced mini-batches on the fly during training, ensuring every gradient update sees equal representation from all classes.

### Why use this?

When you train a neural network on imbalanced data with standard mini-batches, the model tends to predict the majority class for everything -- it achieves high accuracy by being wrong on the rare but important minority class. Common workarounds like oversampling the entire dataset before training are memory-intensive and can lead to overfitting on duplicated minority samples.

This workflow uses imbalanced-learn's `BalancedBatchGenerator` to under-sample the majority class *per batch* during training. The result is a model that learns from both classes equally without inflating the dataset size, leading to better minority-class recall and higher ROC-AUC scores.

### When to use this?

Use this workflow when:
- You have a **binary classification task** with significant class imbalance (e.g., 90/10 or worse)
- You are training a **Keras/TensorFlow** neural network
- Your dataset is **tabular** (structured features, not images/text)
- Whole-dataset resampling would be too expensive in terms of memory or training time

**Example use cases:**
- Fraud detection (rare fraudulent transactions vs. normal ones)
- Medical diagnosis (rare disease vs. healthy patients)
- Insurance claim prediction (rare claims vs. no-claims)
- Churn prediction (small fraction of churners)

---

## Quick Start

### Prerequisites

- Python 3.10+
- TensorFlow 2.12+ (CPU is sufficient for tabular data)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-scikit-learn-contrib-imbalanced-learn-balanced-deep-learning-training.git
cd workflow-scikit-learn-contrib-imbalanced-learn-balanced-deep-learning-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train on a synthetic imbalanced dataset (works out of the box)
python scripts/train.py --config config/default.yaml

# Compare balanced vs. imbalanced training with cross-validation
python scripts/evaluate.py --config config/default.yaml --folds 3
```

---

## Project Structure

```
workflow-scikit-learn-contrib-imbalanced-learn-balanced-deep-learning-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Hyperparameters and data settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py            # Dataset generation and CSV loading
│   │   └── preprocessing.py      # ColumnTransformer-based feature pipelines
│   ├── models/
│   │   ├── __init__.py
│   │   └── network.py            # Keras Sequential model builder
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # BalancedBatchGenerator training loop
│   └── utils/
│       ├── __init__.py
│       └── config.py             # YAML config loading with defaults
├── scripts/
│   ├── train.py                  # Main training entry point
│   ├── evaluate.py               # Balanced vs. imbalanced comparison
│   └── train_csv.py              # Train on a CSV dataset
└── tests/
    ├── __init__.py
    ├── test_data.py              # Data loading tests
    └── test_config.py            # Config loading tests
```

**Why this structure?** This follows standard ML project conventions: `src/` separates data handling, model definition, and training logic into independent modules. `scripts/` provides clear entry points. `config/` externalizes hyperparameters so experiments can be modified without editing code.

---

## Configuration

All parameters are set in `config/default.yaml`. Create new YAML files for different experiments.

### Key Parameters

| Section | Parameter | Description | Default |
|---------|-----------|-------------|---------|
| `data` | `n_samples` | Total samples in synthetic dataset | `10000` |
| `data` | `majority_fraction` | Proportion of majority class | `0.9` |
| `data` | `test_size` | Fraction held out for testing | `0.2` |
| `model` | `hidden_layers` | List of hidden layer widths | `[128, 64, 32]` |
| `model` | `dropout_rate` | Dropout probability per layer | `0.3` |
| `model` | `use_batch_norm` | Apply BatchNormalization | `true` |
| `training` | `epochs` | Number of training epochs | `10` |
| `training` | `batch_size` | Samples per balanced mini-batch | `256` |
| `training` | `optimizer` | Keras optimizer | `adam` |
| `evaluation` | `predict_batch_size` | Batch size during prediction | `1000` |

---

## Detailed Usage

### Step-by-Step Guide

**Step 1 -- Data Loading:** The workflow generates a synthetic imbalanced binary classification dataset using `sklearn.datasets.make_classification`. For real data, use `scripts/train_csv.py` with a CSV file.

**Step 2 -- Preprocessing:** Features are standardized using `StandardScaler` via a `ColumnTransformer`. For CSV data with mixed types, you can specify numerical and categorical columns for appropriate encoding.

**Step 3 -- Model Architecture:** A Keras `Sequential` model is built with configurable dense layers, dropout, and batch normalization. The architecture is defined in `config/default.yaml`.

**Step 4 -- Balanced Training:** The `BalancedBatchGenerator` from imbalanced-learn wraps the training data. For each batch, it applies `RandomUnderSampler` to produce a class-balanced subset. The generator implements the Keras `PyDataset`/`Sequence` interface and is passed directly to `model.fit()`.

**Step 5 -- Evaluation:** The trained model is evaluated on the *original imbalanced* test set using ROC-AUC score, which is threshold-independent and suitable for imbalanced settings.

### Training on a CSV Dataset

```bash
python scripts/train_csv.py \
    --csv data/train.csv \
    --target target \
    --id-column id \
    --numerical-columns age income score \
    --categorical-columns gender region
```

### Advanced Options

Override config values from the command line:

```bash
python scripts/train.py --config config/default.yaml --epochs 20 --batch-size 512
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows PEP 8 conventions.

---

## References

- [imbalanced-learn documentation](https://imbalanced-learn.org/stable/)
- [BalancedBatchGenerator API reference](https://imbalanced-learn.org/stable/references/generated/imblearn.keras.BalancedBatchGenerator.html)
- [imbalanced-learn GitHub repository](https://github.com/scikit-learn-contrib/imbalanced-learn)
- [Porto Seguro Keras example](https://imbalanced-learn.org/stable/auto_examples/applications/porto_seguro_keras_under_sampling.html) (original reference implementation)

---

## License

MIT
