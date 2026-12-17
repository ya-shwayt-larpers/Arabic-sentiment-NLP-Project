# Arabic Sentiment Analysis — MARBERTv2

Arabic sentiment classification project developed as part of the Basics of AI Skills course (NLP Track).

This work focuses on fine-tuning **UBC-NLP/MARBERTv2** to classify Arabic reviews into five sentiment classes based on star ratings (1 to 5 stars).

## Dataset

The processed LABR dataset is divided into:

| Split | Samples |
|---|---:|
| Training | 10,054 |
| Validation | 1,437 |
| Test | 2,873 |
| **Total** | **14,364** |

Label mapping:

- 0 → 1 star
- 1 → 2 stars
- 2 → 3 stars
- 3 → 4 stars
- 4 → 5 stars

## Notebooks

- `MARBERTv2_LABR_Finetuning.ipynb`: Model fine-tuning, evaluation, and result generation.
- `MARBERTv2_Hyperparameter_Tuning.ipynb`: Experiments with different learning rates and hyperparameter selection.

## Main Results

The main MARBERT evaluation on the test set:

| Metric | Score |
|---|---:|
| Accuracy | 0.5050 |
| Macro Precision | 0.5009 |
| Macro Recall | 0.5059 |
| Macro F1 | 0.5020 |
| Weighted F1 | 0.5011 |

The main experiment used a learning rate of `1e-5`, maximum sequence length of 384, training batch size of 16, and evaluation batch size of 32.

## Hyperparameter Tuning

Three learning rates were compared:

| Learning Rate | Validation Macro F1 |
|---|---:|
| 1e-5 | 0.5112 |
| 2e-5 | 0.5007 |
| 3e-5 | 0.5036 |

The selected learning rate was `1e-5`.

The tuning experiment's final test results are stored separately in `results/MARBERTv2_Tuning/final_test_results.json`.

## Project Structure

```text
Arabic-sentiment-NLP-Project/
├── data/
│   └── processed/
├── notebooks/
│   ├── MARBERTv2_LABR_Finetuning.ipynb
│   └── MARBERTv2_Hyperparameter_Tuning.ipynb
├── results/
│   ├── MARBERTv2_Tuning/
│   ├── figures/
│   ├── metrics/
│   ├── predictions/
│   └── training_history/
├── src/
├── requirements.txt
├── .gitignore
└── README.md
```

## Results Files

- `results/metrics/MARBERT.json`: Main model test metrics and evaluation details.
- `results/predictions/MARBERT_test_predictions.csv`: Test-set predictions.
- `results/training_history/MARBERT_training_history.csv`: Main training history.
- `results/MARBERTv2_Tuning/`: Hyperparameter tuning configuration, comparison, and evaluation outputs.
- `results/figures/`: Main evaluation plots.

## Setup

```bash
git clone https://github.com/ya-shwayt-larpers/Arabic-sentiment-NLP-Project.git
cd Arabic-sentiment-NLP-Project
pip install -r requirements.txt
```

The notebooks were developed for Google Colab and use Hugging Face Transformers and PyTorch.