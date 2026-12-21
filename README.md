# Arabic Book Review Sentiment Analysis — XLM-RoBERTa (`xlm-roberta-base`)

Fine-tuning **`xlm-roberta-base`** for **5-class Arabic book review rating classification** on the official shared **LABR** dataset splits, following the team's unified evaluation pipeline (`src/shared_utils.py`, `schema_version: 2`).

---

## 1. Dataset & Label Mapping

The notebook loads the official shared splits directly from the team repository and verifies their **SHA-256 checksums** via `load_shared_splits()` before training:

| Split | Samples | Purpose |
|---|---:|---|
| `train.csv` | 10,054 | Model fine-tuning |
| `val.csv` | 1,437 | Learning-rate selection & early stopping |
| `test.csv` | 2,873 | Final held-out evaluation (run once on the selected model) |

- **Input column:** Raw `text` (no aggressive cleaning or stopword removal; SentencePiece tokenization handles Arabic morphology and punctuation).
- **Label mapping (`0`–`4`):**
  - `0`: 1 star
  - `1`: 2 stars
  - `2`: 3 stars
  - `3`: 4 stars
  - `4`: 5 stars

---

## 2. Training Setup & Hyperparameters

| Setting | Value |
|---|---|
| Pretrained Checkpoint | `xlm-roberta-base` (12 Encoder layers, hidden size 768, ~278M parameters, 250,002 SentencePiece vocab) |
| Platform | Google Colab (T4 GPU, `fp16=True`) |
| Max Sequence Length (`MAX_LEN`) | `384` (dynamic padding via `DataCollatorWithPadding`) |
| Learning Rates Searched | `1e-5`, `2e-5`, `3e-5` |
| Train / Eval Batch Size | `16` / `32` |
| Max Epochs | `5` |
| Early Stopping | `EarlyStoppingCallback(early_stopping_patience=2)` |
| Warmup Steps / Weight Decay | `315` / `0.01` |
| Random Seed | `42` (`set_seed(42)` before each run) |
| Selection Metric | Validation Macro F1 (`eval_f1` via `trainer_compute_metrics`) |

---

## 3. Learning-Rate Search Results (Validation Set)

All three learning rates were trained under identical settings and evaluated on `val.csv` (`1,437` reviews). The `3e-5` run collapsed (a known instability at higher learning rates for XLM-R) and is reported transparently:

| Learning Rate | Val Macro F1 | Val Accuracy | Best Epoch | Epochs Run | Train Time (s) | Selected |
|---|---:|---:|---:|---:|---:|:---:|
| **`1e-5`** | **0.4739** | **0.4760** | **4** | 5 | 245.3 | **Yes** |
| `2e-5` | 0.4677 | 0.4711 | 4 | 5 | 247.1 | No |
| `3e-5` | 0.0712 | 0.2032 | 5 | 5 | 246.0 | No (collapsed) |

---

## 4. Final Test Set Results (`lr = 1e-5`, Best Epoch = 4)

Evaluated once on the complete held-out `test.csv` (`2,873` reviews) using the best saved checkpoint:

- **Test Macro F1:** **`0.4666`** (95% Bootstrap CI: **`0.4479 – 0.4823`**)
- **Test Accuracy:** **`0.4706`**
- **Schema Validation:** Passed `validate_result_file()` (`schema_version: 2`)

---

## 5. Notebook Pipeline Overview

1. **Mount Drive & Fetch Official Files:** Mounts Google Drive and downloads `train.csv`, `val.csv`, `test.csv`, `checksums.json`, and `src/shared_utils.py`.
2. **Imports & Team Utilities:** Loads `transformers`, `datasets`, and shared evaluation utilities.
3. **Data Verification & Tokenization:** Verifies SHA-256 checksums, converts splits to `DatasetDict`, tokenizes with `MAX_LEN=384` (`batched=True`), and configures dynamic padding.
4. **Learning-Rate Tuning & Training:** Runs the 3-LR sweep with `seed=42` and early stopping, saves the best model weights and tokenizer to Google Drive, and cleans up temporary local checkpoints.
5. **Final Test Evaluation:** Reloads the best saved model from Drive and runs inference on `test.csv`.
6. **Team Artifacts Export:** Calls `evaluate_and_save("XLM-R", ...)` and `validate_result_file(...)` to generate team-compliant metrics, predictions, training histories, and config JSON.
7. **Visualizations:** Generates and saves the test confusion matrix and training/validation loss & F1 curves.

---

## 6. Output Files & Repository Contents

```text
results/
├── metrics/
│   └── XLM-R.json                       # Team-standard metrics (schema_version: 2)
├── predictions/
│   └── XLM-R_test_predictions.csv       # Test predictions (id, label, prediction)
├── history/
│   ├── XLM-R_training_history.csv       # Best run training/eval log
│   └── XLM-R_lr_search.csv              # Full 3-LR sweep comparison
└── figures/
    ├── XLM-R_confusion_matrix.png       # 5x5 test confusion matrix
    └── XLM-R_loss_curves.png            # Train/val loss & val macro F1 curves
models/
└── XLM-R_config.json                    # Model & training configuration
```

> **Note:** Trained model weights (`saved_xlmr_sentiment/model.safetensors`, ~1.1 GB) are stored on Google Drive rather than committed to GitHub due to repository file size limits.
