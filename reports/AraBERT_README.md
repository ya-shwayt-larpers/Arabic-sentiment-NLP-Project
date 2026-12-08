# AraBERT on LABR (5-class Arabic sentiment)

Fine-tuning of `aubmindlab/bert-base-arabertv02` on the shared LABR split of this project. The task is to predict the star rating (1 to 5) of an Arabic book review. The data, split, seed, training settings and metrics are the shared ones of the project; the only difference from the other models is the text pre-processing (see below).

- Notebook: `notebooks/AraBERT_LABR_Finetuning.ipynb` (executed on Google Colab, outputs saved)
- Result file: `results/metrics/AraBERT.json`
- Owner: [FILL IN: name]

## Result in one table (test set, 2,873 reviews)

| Model | Accuracy | Macro F1 (95% interval) | Within 1 star | MAE (stars) | QWK |
|---|---|---|---|---|---|
| AraBERT (this file) | 0.4943 | 0.4902 (0.4719 to 0.5064) | 0.874 | 0.670 | 0.736 |
| MARBERTv2 | 0.5050 | 0.5020 (0.4826 to 0.5191) | 0.881 | 0.653 | 0.740 |
| TF-IDF + Logistic Regression | 0.4424 | 0.4408 (0.4231 to 0.4567) | 0.811 | 0.822 | 0.623 |

The macro F1 of AraBERT and MARBERTv2 lie within each other's intervals, so this file does not claim that one is better. Both are above the baseline, whose interval does not overlap theirs. The intervals are bootstrap intervals over the test reviews of each model separately; they are not a paired test. Full table with intervals for every metric: `results/ordinal_metrics.md`.

## Data

Official shared files in `data/processed/` (not changed): train 10,054, validation 1,437, test 2,873 reviews, stratified, seed 42, labels 0 to 4 = 1 to 5 stars. The model reads the column `text` (original review). Source dataset: LABR (Aly and Atiya, ACL 2013), 14,695 reviews before cleaning. See `data/README.md`.

## Pre-processing (the one difference from the other models)

The other Transformers read the raw `text`. For AraBERT the review text goes through the authors' own pre-processor (`arabert.ArabertPreprocessor`, model name `aubmindlab/bert-base-arabertv02`, no Farasa segmentation for this checkpoint) before tokenization. The same function is applied to train, validation and test; the shared files are not modified.

What it does to this data (measured on all 14,364 reviews of the three files): no review becomes empty; it separates punctuation from words with spaces (mean words per review 61.4 before, 65.7 after); it shortens repeated letters (reviews with a letter repeated three or more times: 1,356 before, 22 after); text smileys such as `:)` (present in 1,301 reviews) are split into `: )` in 1,096 of them. The data contains no Unicode emoji.

Raw-text variant: [FILL IN: not run / validation macro F1 raw = ..., with pre-processor = ... (best epoch)]. If both variants were run, the one that is reported was chosen on the validation macro F1, never on the test set.

## Training settings

Identical to the MARBERTv2 run, so the training budgets are comparable.

| Setting | Value |
|---|---|
| Checkpoint | `aubmindlab/bert-base-arabertv02` (135,197,189 parameters, 540.8 MB) |
| Max length | 384 tokens (2.6% of the training reviews are cut; median 43 tokens, 95th percentile 273, model limit 512) |
| Learning rate, schedule | 1e-5, linear, 315 warmup steps |
| Batch size (train / eval) | 16 / 32 |
| Epochs | at most 5, early stopping with patience 2 |
| Weight decay, clipping | 0.01, 1.0 |
| Precision | fp16 |
| Seed | 42 |
| Best epoch chosen by | validation macro F1 |
| Hardware | Google Colab GPU [FILL IN: GPU type] |
| Training time, inference | 923 s (15.4 min); 5.56 ms per review on the GPU (not comparable with the CPU time of the baseline) |

## Training curve (validation)

| Epoch | Train loss | Validation loss | Validation accuracy | Validation macro F1 |
|---|---|---|---|---|
| 1 | 1.4409 | 1.1678 | 0.4816 | 0.4643 |
| 2 | 1.1395 | 1.1702 | 0.4746 | 0.4684 |
| 3 | 1.0140 | 1.1386 | 0.5003 | 0.5032 |
| **4** | 0.9094 | 1.1777 | 0.5094 | **0.5058** |
| 5 | 0.8235 | 1.1952 | 0.4948 | 0.4940 |

Epoch 4 is the selected checkpoint. The validation set has 1,437 reviews, so its 95% interval on an accuracy near 0.50 is about plus or minus 0.026: the difference between epochs 3 and 4 is within that noise. After epoch 4 the validation loss rises while the training loss keeps falling (overfitting), so early stopping did its job. Figure: `results/figures/AraBERT_loss_curves.png`.

## Test results

Test file read once, at the end (Part 5 of the notebook), with the epoch-4 checkpoint.

| Metric | Value |
|---|---|
| Accuracy | 0.4943 (0.4758 to 0.5113) |
| Macro precision / recall | 0.4897 / 0.4953 |
| Macro F1 | 0.4902 (0.4719 to 0.5064) |
| Weighted F1 | 0.4892 |
| Within 1 star | 0.874 (0.861 to 0.885) |
| Mean absolute error | 0.670 stars (0.643 to 0.700) |

| True rating | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 star | 0.669 | 0.699 | 0.683 | 564 |
| 2 stars | 0.468 | 0.372 | 0.415 | 575 |
| 3 stars | 0.384 | 0.356 | 0.370 | 578 |
| 4 stars | 0.384 | 0.395 | 0.389 | 580 |
| 5 stars | 0.543 | 0.655 | 0.594 | 576 |

Confusion matrix (rows = true rating, columns = predicted rating), figure `results/figures/AraBERT_confusion_matrix.png`:

| | pred 1 | pred 2 | pred 3 | pred 4 | pred 5 |
|---|---|---|---|---|---|
| true 1 | 394 | 102 | 41 | 9 | 18 |
| true 2 | 148 | 214 | 121 | 65 | 27 |
| true 3 | 29 | 108 | 206 | 164 | 71 |
| true 4 | 7 | 25 | 118 | 229 | 201 |
| true 5 | 11 | 8 | 51 | 129 | 377 |

## Where the errors fall

Computed from the confusion matrices by `src/ordinal_metrics.py` (95% intervals in `results/ordinal_metrics.md`, figure `results/figures/ordinal_error_structure.png`).

| Metric | AraBERT | MARBERTv2 | TF-IDF + LR |
|---|---|---|---|
| 3-class accuracy (1-2 / 3 / 4-5 stars merged) | 69.6% | 70.6% | 62.8% |
| Polarity right on reviews that truly have 1-2 or 4-5 stars and are not labelled 3 stars by the model | 91.3% | 91.8% | 84.7% |
| Share of those reviews the model answered (did not label 3 stars) | 86% | 86% | 83% |
| Polarity flips (1-2 predicted as 4-5, or the reverse) | 7.4% | 7.0% | 12.7% |

The polarity row is not the accuracy of a model trained for two classes: a real binary model has no "3 stars" option.

## Near-duplicate check

Test reviews that are very similar to a training review (cosine similarity of at least 0.80 / 0.90 / 0.95: 25 / 18 / 14 reviews) are left out in `results/sensitivity_table.csv`. For AraBERT the macro F1 moves from 0.4902 to 0.4893 / 0.4895 / 0.4897, so the result does not depend on them. The full test set is the main result.

## Discussion

The exact 5-class score is around 50% because the task asks for the exact star rating, and most errors are neighbouring ratings. For AraBERT, 87.4% of the test predictions are within one star of the true rating (MAE 0.67 stars, quadratic weighted kappa 0.74). The ratings 2, 3 and 4 stars are the hardest: only 36 to 39% of them are predicted exactly and 47 to 55% land one star away, while 1 and 5 stars are predicted exactly in 70% and 65% of the cases. If the ratings are merged into negative (1-2), neutral (3) and positive (4-5), accuracy rises to 69.6%. On the reviews that truly have 1-2 or 4-5 stars and that the model does not label as 3 stars (86% of them), the polarity is right in 91.3% of the cases, and 7.4% are flipped to the opposite polarity. The original LABR paper also reports a large gap between the tasks (accuracy 0.426 for 5 classes versus 0.827 for 2 classes, balanced sets; other classifiers and another split, so only a rough comparison). AraBERT and MARBERTv2 cannot be told apart on this test set, and both clearly beat the TF-IDF baseline.

## Files of this model

| File | Content |
|---|---|
| `notebooks/AraBERT_LABR_Finetuning.ipynb` | executed notebook with outputs |
| `results/metrics/AraBERT.json` | metrics, intervals, confusion matrix, configuration, near-duplicate table |
| `results/predictions/AraBERT_test_predictions.csv` | one prediction per test review (`id`, `label`, `prediction`) |
| `results/training_history/AraBERT_training_history.csv` | loss and validation scores per epoch |
| `results/figures/AraBERT_loss_curves.png`, `AraBERT_confusion_matrix.png` | figures |
| `analysis/token_length_AraBERT.json` | token-length report of the AraBERT tokenizer |
| `models/AraBERT_config.json` | configuration of the run |
| Weights | not in Git (too large). Link: [FILL IN: Google Drive or Hugging Face link] |

## How to reproduce

1. Open `notebooks/AraBERT_LABR_Finetuning.ipynb` in Google Colab and choose a GPU runtime.
2. Run the first setup cell and upload `LABR_Project_Final_Clean.zip` when asked.
3. Run all cells from top to bottom (`USE_ARABERT_PREPROCESSOR = True` for the reported result). Do not change the data, the split or the seed.
4. The last cell downloads `AraBERT_results.zip`; unzip it inside the repository folder.
5. Check the result file: `python -c "import sys; sys.path.insert(0,'src'); import shared_utils as su; print(su.validate_result_file('results/metrics/AraBERT.json'))"`.

A new run can give slightly different numbers.

## Limits of this result

- One run with one seed (42). Differences of one or two points between runs or between models are inside the noise of a 2,873-review test set (interval about plus or minus 0.018).
- The comparison with MARBERTv2 is not a paired test: its prediction file was not recovered, and its metrics file was rebuilt from saved notebook outputs.
- AraBERT used its own pre-processor and the other models used raw text, so a difference between models can come from the pre-processing as well as from the checkpoint.
- Labels are star ratings written by the reviewers; neighbouring ratings are subjective, which limits what any model can reach on the exact 5-class task.
