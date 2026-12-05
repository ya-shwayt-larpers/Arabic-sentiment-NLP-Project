# Arabic-sentiment-NLP-Project

Arabic sentiment analysis project (Basics of AI Skills course, NLP track). The goal is to classify Arabic text as positive or negative using AraBERT, and to provide a GUI where a user can enter text and see the predicted sentiment.

## Project Structure

```
Arabic-sentiment-NLP-Project/
├── api/               Backend that loads the trained model and serves predictions to the GUI
├── data/
│   ├── raw/           Original dataset, never edited by hand
│   └── processed/     Cleaned and split data (train / validation / test)
├── notebooks/         Jupyter notebooks for exploration, preprocessing, training, and evaluation
├── src/               Reusable Python code (cleaning functions, data loading, training, evaluation)
├── models/            Trained model files and checkpoints
├── reports/           Final report, plots, and result tables
├── requirements.txt   Python dependencies
├── .gitignore         Files Git should ignore
└── README.md          This file
```

## Folder Details

| Folder | What goes inside | Who uses it |
|--------|------------------|-------------|
| `api/` | `app.py` and any backend code that exposes the model to the GUI | GUI team |
| `data/raw/` | The original dataset exactly as downloaded | Everyone (read only) |
| `data/processed/` | Output of the preprocessing step | Training and evaluation |
| `notebooks/` | `.ipynb` files, named with a number prefix such as `01_eda.ipynb`, `02_preprocessing.ipynb` | Everyone |
| `src/` | `.py` modules imported by the notebooks and the API | Everyone |
| `models/` | Saved model weights and tokenizer files | API and evaluation |
| `reports/` | Final report document, confusion matrix, training curves | Documentation |

## Setup

## awl mara bs t3mly kda 
git clone https://github.com/ya-shwayt-larpers/Arabic-sentiment-NLP-Project.git
cd Arabic-sentiment-NLP-Project
git checkout -b your name        # اسمها هي
git push -u origin your name

## every commit write this in teminal 
git checkout janna
git pull origin main           # تسحب آخر تعديلات main جوه branch بتاعها
# تشتغل في الفولدر بتاعها...
git add .
git commit -m "Describe what you did"
git push

## Team Workflow

1. Never push directly to `main`.
2. Create a branch for your task: `git checkout -b feature/your-task`.
3. Commit, push the branch, and open a Pull Request.
4. Another team member reviews and merges.
5. Large files (models, big datasets) are not committed. Share them through Kaggle or Hugging Face and put the link here.

## Team

- Add member names here
