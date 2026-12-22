# Arabic Sentiment Analysis on LABR (5 star classes)

Course project: *Basics of AI Skills* (NLP track), project 8.
We fine-tune and compare six pretrained transformers, plus a TF-IDF + Logistic Regression baseline, on the LABR book-review dataset. Each review has to be classified into one of five star ratings. The main metric is **macro F1** on a test set that was used once per model.

**Result in one line:** MARBERT has the best test macro F1 (0.502); CAMeLBERT has the best validation macro F1 (0.5112) and is the model chosen by our selection rule. Four transformers beat the TF-IDF baseline (0.441); Multilingual BERT and DistilBERT do not.

## 1. Task and data

- **Dataset:** LABR (Large-scale Arabic Book Reviews). 14,695 reviews, 14,364 after removing duplicates.
- **Target:** star rating 1 to 5 (stored as `label = stars - 1`, so 0 to 4).
- **Split:** 70 / 10 / 20, stratified, seed 42.

| Split | Reviews |
| --- | --- |
| train | 10,054 |
| validation | 1,437 |
| test | 2,873 |

- Files are in `data/processed/` (`train.csv`, `val.csv`, `test.csv`; columns `id, text, text_baseline, label, label_name`). Every model reads the column `text`, raw, with no cleaning.
- All notebooks verify the SHA-256 checksums of the three files (`data/processed/checksums.json`), so every model is trained and tested on identical data.
- The test set is almost balanced (564 to 580 reviews per class), so chance level is 0.20.

## 2. Models

| Model | Checkpoint | Owner | Weights (Drive) |
| --- | --- | --- | --- |
| MARBERT | `UBC-NLP/MARBERTv2` | Ganna | [link to be added] |
| AraBERT | `aubmindlab/bert-base-arabertv02` | Alaa | [link to be added] |
| CAMeLBERT | `CAMeL-Lab/bert-base-arabic-camelbert-msa` | Basmala | [link to be added] |
| XLM-R | `xlm-roberta-base` | Gowayria | [link to be added] |
| Multilingual BERT | `bert-base-multilingual-cased` | Habiba | [link to be added] |
| DistilBERT | `distilbert-base-multilingual-cased` | Amna | [link to be added] |
| TF-IDF + Logistic Regression (baseline) | scikit-learn | Ganna | not needed (`models/TFIDF_LR*`) |

## 3. Training protocol (identical for all transformers)

| Setting | Value |
| --- | --- |
| Max sequence length | 384 tokens |
| Batch size (train / eval) | 16 / 32 |
| Max epochs | 5, early stopping patience 2 |
| Weight decay, warmup | 0.01, 315 steps |
| Optimizer, scheduler | AdamW, linear decay, max grad norm 1.0 |
| Precision, seed | fp16, 42 |
| Model selection | best epoch by validation macro F1 |

**Hyperparameter tuning:** the learning rate was searched over 1e-5, 2e-5 and 3e-5 for each model. The value with the best validation macro F1 was kept, and the test set was evaluated once with the final model. Everything else stayed fixed so that models are comparable.

| Model | Selected learning rate |
| --- | --- |
| MARBERT, CAMeLBERT, DistilBERT | 1e-5 |
| XLM-R, Multilingual BERT | 2e-5 |
| AraBERT | 3e-5 |

## 4. Results (test set, 2,873 reviews)

| Model | Val macro F1 | Test macro F1 (95% CI) | Test accuracy | MAE (stars) | Within ±1 star |
| --- | --- | --- | --- | --- | --- |
| MARBERT | 0.5074 | 0.5020 (0.483 to 0.519) | 0.5050 | 0.653 | 0.881 |
| AraBERT | 0.4978 | 0.4875 (0.470 to 0.503) | 0.4828 | 0.655 | 0.893 |
| XLM-R | 0.4861 | 0.4776 (0.460 to 0.494) | 0.4775 | 0.720 | 0.860 |
| CAMeLBERT | 0.5112 | 0.4722 (0.455 to 0.489) | 0.4744 | 0.718 | 0.860 |
| TF-IDF + LR (baseline) | 0.4222 | 0.4408 (0.423 to 0.457) | 0.4424 | 0.822 | 0.811 |
| Multilingual BERT | 0.4497 | 0.4334 (0.415 to 0.451) | 0.4274 | 0.798 | 0.836 |
| DistilBERT | 0.4357 | 0.4166 (0.398 to 0.433) | 0.4180 | 0.886 | 0.788 |

MAE is the mean absolute error in stars (lower is better). Within ±1 star is the share of predictions at most one star away. Confidence intervals come from a bootstrap over the test reviews.

Cost (see the note on hardware below):

| Model | Parameters (M) | Size (MB) | Inference (ms per review) |
| --- | --- | --- | --- |
| TF-IDF + LR | 1.1 | 9.6 | 0.48 |
| CAMeLBERT | 109.1 | 416.9 | 1.00 |
| AraBERT | 135.2 | 540.8 | 4.51 |
| DistilBERT | 135.3 | 545.2 | 3.10 |
| MARBERT | 162.8 | 651.0 | 5.95 |
| Multilingual BERT | 177.9 | 711.5 | 5.85 |
| XLM-R | 278.0 | 1077.0 | 0.96 |

Training and inference times were not all measured on the same GPU (CAMeLBERT and XLM-R look much faster than the rest), so use the cost table as a rough guide only.

Figures are in `results/comparison/`:

- `macro_f1_test.png`: test macro F1 with 95% intervals; the baseline is drawn lighter
- `tradeoff.png`: accuracy against inference time, bubble size = model size
- `per_class_f1.png`: F1 for each star class and model
- `confusion_matrices.png` and `best_confusion_matrix.png`: row-normalised confusion matrices

## 5. Discussion

- **Pretraining matters.** MARBERT, AraBERT and XLM-R have test intervals that do not overlap the baseline's; CAMeLBERT's overlaps it only slightly. Multilingual BERT and DistilBERT fall below the baseline's point estimate, though their intervals overlap it.
- **The top four are close.** Their test scores span 0.030 and each interval is about ±0.017, so only large gaps are reliable.
- **Errors are mostly small.** For MARBERT, 76% of the errors are exactly one star off. Polarity flips (1 star predicted as 5 or the reverse) happen in 2 to 3% of those classes.
- **Hard classes.** F1 is 0.56 to 0.67 for 1 star and 0.51 to 0.61 for 5 stars, but only 0.30 to 0.44 for 2, 3 and 4 stars. The 4 versus 5 star boundary is the largest single confusion, and every model predicts 5 stars more often than they occur.
- **Different metrics, different winners.** MARBERT is best on macro F1 and MAE; AraBERT is best on within ±1 star.

The full discussion, error analysis and limitations are in `docs/final_discussion.md`.

## 6. Best model

The selection rule, fixed before the test results were read, is: highest validation macro F1 among the transformers (the baseline cannot win). By this rule the best model is **CAMeLBERT** (validation 0.5112, test macro F1 0.4722). It is the model used for LIME and for the demo application.

Its lead over MARBERT on validation is only 0.004, which is within the noise of a 1,437-review validation set, and MARBERT is ahead on the test set (0.502 against 0.472). We report both and keep the choice made by the rule instead of changing it after seeing the test scores. The choice is recorded in `results/comparison/best_model.json`.

## 7. Repository structure

```
data/processed/       train.csv, val.csv, test.csv, checksums.json
notebooks/            one notebook per model
results/metrics/      <MODEL>.json  (team schema v2: metrics, per-class, confusion matrix, config, checksums)
results/predictions/  <MODEL>_test_predictions.csv  (id, label, prediction)
results/training_history/  <MODEL>_training_history.csv
results/figures/      per-model confusion matrix and loss curves
results/comparison/   comparison_table.csv / .md, best_model.json, comparison figures
models/               <MODEL>_config.json (weights are on Drive: files above 100 MB are not in git)
src/                  shared_utils.py, compare_models.py
docs/                 one page per team member, final discussion
```

Model weights are too large for GitHub. Each model's Drive link is in the table in section 2.

## 8. How to reproduce

1. Install dependencies: `pip install -r requirements.txt`.
2. Open a model's notebook from `notebooks/` in Google Colab with a GPU (T4 is enough). It checks the data checksums, runs the learning-rate search, evaluates once on the test set and writes the files listed in section 7.
3. Put every model's `results/metrics/<MODEL>.json` in one folder and run:

```
python src/compare_models.py --metrics-dir results/metrics --out results/comparison --baseline "TF-IDF"
```

This produces the comparison table, the figures and `best_model.json`.

## 9. Demo application (bonus)

A small FastAPI service with a web page, in `api/`, predicts the star rating of a review in real time using the best model. It reads `results/comparison/best_model.json` to decide which model to load. **[Add start command and screenshot once the weights are in place.]**

## 10. Limitations

- One training run per model (seed 42); differences below about 0.01 macro F1 are ties.
- Only the learning rate was tuned (three values). Longer training might help CAMeLBERT and DistilBERT, which reached their best epoch at the 5-epoch limit.
- Reviews are cut at 384 tokens (7.2% of reviews for Multilingual BERT).
- Timing is not comparable across models because of different GPUs.
- A near-duplicate check (test reviews very similar to training reviews) changed MARBERT's macro F1 by −0.0003; it is still pending for the other models.
- One domain (book reviews) with subjective star labels.

## 11. Team

| Member | Contribution |
| --- | --- |
| Amna | Team leader; DistilBERT; model comparison and evaluation; README and discussion; FastAPI demo |
| Ganna | MARBERT; TF-IDF baseline; shared utilities |
| Alaa | AraBERT; repository |
| Basmala | CAMeLBERT |
| Habiba | Multilingual BERT |
| Gowayria | XLM-R |
