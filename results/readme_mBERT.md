# Multilingual BERT: Arabic Sentiment Analysis on LABR

Part of the team project **Basic of AI Skills, NLP Track, Project 8: Arabic Sentiment Analysis**.
This file documents one model of the comparison: **Multilingual BERT** (`bert-base-multilingual-cased`), fine-tuned to predict the star rating (5 classes) of Arabic book reviews.

- **Model notebook:** `notebooks/mBERT_LABR_Finetuning_lr_search.ipynb`
- **Notebook owner:** TODO: your name
- **Dataset:** LABR (Large-scale Arabic Book Reviews), file `labr_all.csv`

> Numbers marked **TODO** must be copied from the executed notebook before this file is pushed. Nothing in this README is estimated.

## 1. Task and data

The task is 5-class classification: label `0` = 1 star ... label `4` = 5 stars.

All models in the project use the **same shared split** (stratified 70 / 10 / 20, seed 42). Exact duplicates and duplicate reviews with conflicting labels were removed by the data team (14,695 raw reviews, 14,364 kept).

| Split | Reviews | 1 star | 2 stars | 3 stars | 4 stars | 5 stars |
|---|---|---|---|---|---|---|
| Train | 10,054 | 1,975 | 2,014 | 2,020 | 2,027 | 2,018 |
| Validation | 1,437 | 282 | 288 | 289 | 290 | 288 |
| Test | 2,873 | 564 | 575 | 578 | 580 | 576 |

The model reads the original `text` column with no cleaning, using its own tokenizer. The split files are loaded with `shared_utils.load_shared_splits`, which checks their SHA-256 checksums. The test set is loaded only after model selection.

## 2. Model

- Checkpoint: `bert-base-multilingual-cased` with a new 5-class classification head. All layers are fine-tuned.
- Parameters: TODO (printed in the notebook)
- Maximum sequence length: **384** tokens, the team setting used for every Transformer. It was not tuned for this model. Share of training reviews longer than 384 tokens with this tokenizer: TODO (see `analysis/token_length_mBERT.json`).

## 3. Experiments

Three runs with the same configuration. **Only the learning rate changes.**

| Setting | Value |
|---|---|
| Learning rates | 1e-5, 2e-5, 3e-5 |
| Training batch size | 16 |
| Evaluation batch size | 32 |
| Maximum epochs | 5 (early stopping with patience 2) |
| Warmup steps | 315 |
| Weight decay | 0.01 |
| Mixed precision | fp16 |
| Seed | 42 (set before every run) |

**Selection protocol**

1. Train one model for each learning rate on the training set. Inside each run the best epoch is chosen by validation macro F1.
2. Compare the three runs on the **validation set** (accuracy, macro precision, macro recall, macro F1, validation loss).
3. Select the learning rate with the highest validation macro F1.
4. Evaluate **only the selected model** on the test set, once.

This is a small hyperparameter search over **one** hyperparameter (the learning rate). Other hyperparameters were fixed to the team settings and were not tuned.

## 4. Results

### 4.1 Learning rate comparison (validation set)

| Learning rate | Best epoch | Val loss | Val accuracy | Val macro precision | Val macro recall | Val macro F1 |
|---|---|---|---|---|---|---|
| 1e-5 | TODO | TODO | TODO | TODO | TODO | TODO |
| 2e-5 | TODO | TODO | TODO | TODO | TODO | TODO |
| 3e-5 | TODO | TODO | TODO | TODO | TODO | TODO |

Selected learning rate: **TODO** (highest validation macro F1). Source: `results/training_history/mBERT_lr_comparison.csv`.

### 4.2 Test set (selected model only)

| Metric | Value |
|---|---|
| Accuracy | TODO |
| Macro precision | TODO |
| Macro recall | TODO |
| Macro F1 | TODO (95% CI: TODO) |
| Within 1 star | TODO |
| Model size (MB) | TODO |
| Training time of the selected run (min) | TODO |
| Inference time (ms per review, Colab T4 GPU, batched) | TODO |

Source: `results/metrics/Multilingual_BERT.json`. Confusion matrix: `results/figures/mBERT_confusion_matrix.png`.

### 4.3 Comparison with the baseline and MARBERTv2

Test macro F1 on the same split. The baseline and MARBERTv2 values are taken from the team data audit (2026-12-06), not re-run for this file.

| Model | Test macro F1 |
|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.4408 |
| MARBERTv2 | 0.5020 |
| Multilingual BERT (this work) | TODO |

The full six-model comparison table is produced by the team (`src/collect_results.py`).

### 4.4 Error analysis

TODO: fill in after the run, from the confusion matrix and the "most confident mistakes" table of the notebook (which classes are confused, how many predictions are 2 or more stars away, and one or two example reviews).

## 5. Explainability

Explainability (LIME) is done by the evaluation lead on the **best model** of the team comparison. It is not part of this notebook.

## 6. Files

| File | Content |
|---|---|
| `notebooks/mBERT_LABR_Finetuning_lr_search.ipynb` | Training, learning rate comparison, evaluation (run, with outputs) |
| `results/metrics/Multilingual_BERT.json` | Shared result file used in the team comparison |
| `results/predictions/` | Test predictions of this model |
| `results/training_history/mBERT_lr_comparison.csv` | Validation scores of the three runs |
| `results/training_history/mBERT_training_history.csv` | Per-epoch history of the selected run |
| `results/figures/mBERT_confusion_matrix.png` | Confusion matrix on the test set |
| `analysis/token_length_mBERT.json` | Token length report for this tokenizer |
| Model weights | TODO: Google Drive link |

## 7. How to run

1. Open the notebook in Google Colab and select **Runtime > Change runtime type > T4 GPU**.
2. Choose **Runtime > Run all**.
3. When asked, upload the project ZIP (`LABR_Project_*.zip`: contains `src/shared_utils.py`, `data/processed/`, `analysis/`). Allow access to Google Drive.
4. The three runs take about 1 hour in total on a T4 GPU. Each run is saved to Google Drive; if Colab disconnects, run all again and finished runs are loaded.

Library versions used on Colab: TODO (`transformers`, `torch`; printed in the first cells of the notebook).

## 8. Limitations

- Only the learning rate was searched. The best value may lie outside the tested range: TODO (mention this if the selected value is 1e-5 or 3e-5, the edge of the range).
- Single seed (42). The differences between close results may be within random variation.
- The same `MAX_LEN` (384) is used as for the other models; Multilingual BERT splits Arabic words into more pieces than Arabic-specific models, so more long reviews are truncated.
- The data audit found 21 groups of near-identical reviews across splits under a stricter key (7 validation and 15 test reviews have a twin in train). The near-duplicate sensitivity result of this model is in `results/metrics/Multilingual_BERT.json`: TODO.
- Star ratings are subjective, so neighbouring classes are expected to be confused more often than distant ones: TODO (confirm with the confusion matrix).
