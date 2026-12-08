## Ordinal and collapsed metrics (test set)

| Model | Macro F1 | Within 1 star | MAE (stars) | QWK | 3-class accuracy | Polar accuracy, answered (share answered) | Polarity flips |
|---|---|---|---|---|---|---|---|
| AraBERT | 49.0% (47.3% to 50.8%) | 87.4% (86.2% to 88.7%) | 0.670 (0.637 to 0.700) | 0.736 (0.716 to 0.756) | 69.6% (68.0% to 71.4%) | 91.3% (90.2% to 92.6%) (86%) | 7.4% (6.3% to 8.5%) |
| MARBERT | 50.2% (48.4% to 51.9%) | 88.1% (86.9% to 89.3%) | 0.653 (0.623 to 0.683) | 0.740 (0.720 to 0.760) | 70.6% (69.0% to 72.3%) | 91.8% (90.6% to 93.0%) (86%) | 7.0% (6.0% to 8.1%) |
| TF-IDF + Logistic Regression | 44.1% (42.4% to 45.8%) | 81.1% (79.8% to 82.5%) | 0.822 (0.787 to 0.853) | 0.623 (0.598 to 0.647) | 62.8% (61.2% to 64.7%) | 84.7% (83.1% to 86.2%) (83%) | 12.7% (11.5% to 14.1%) |


### Error structure per true rating (share of reviews)

| Model | True stars | Exactly right | One star off | Two or more off |
|---|---|---|---|---|
| AraBERT | 1 | 70% | 18% | 12% |
| AraBERT | 2 | 37% | 47% | 16% |
| AraBERT | 3 | 36% | 47% | 17% |
| AraBERT | 4 | 39% | 55% | 6% |
| AraBERT | 5 | 65% | 22% | 12% |
| MARBERT | 1 | 67% | 21% | 12% |
| MARBERT | 2 | 41% | 46% | 13% |
| MARBERT | 3 | 39% | 45% | 16% |
| MARBERT | 4 | 39% | 55% | 6% |
| MARBERT | 5 | 67% | 20% | 12% |
| TF-IDF + Logistic Regression | 1 | 63% | 22% | 14% |
| TF-IDF + Logistic Regression | 2 | 39% | 41% | 20% |
| TF-IDF + Logistic Regression | 3 | 32% | 43% | 24% |
| TF-IDF + Logistic Regression | 4 | 30% | 56% | 14% |
| TF-IDF + Logistic Regression | 5 | 57% | 22% | 22% |


Notes: test set, 95% bootstrap intervals (1000 draws, seed 42) from the saved confusion matrices. 3-class merges 1-2 stars, 3 stars and 4-5 stars. 'Polar accuracy, answered' uses only reviews that truly have 1-2 or 4-5 stars and leaves out those the model labelled 3 stars; it is not the accuracy of a model trained for two classes. Intervals of different models overlap heavily, so small gaps are not evidence of a better model.
