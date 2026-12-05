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

## Setup (first time only)

```bash
git clone https://github.com/ya-shwayt-larpers/Arabic-sentiment-NLP-Project.git
cd Arabic-sentiment-NLP-Project
pip install -r requirements.txt
```

## Team and Branches

Each member has one personal branch named after her. You work only on your own branch for the whole project. Nobody pushes directly to `main`.

| Member | Branch | Task area |
|--------|--------|-----------|
| Alaa | `alaa` | (write task here) |
| Ammna | `ammna` | (write task here) |
| Janna | `janna` | (write task here) |
| Basmala | `basmala` | (write task here) |
| Jory | `jory` | (write task here) |
| Habiba | `habiba` | (write task here) |

## Team Workflow

### 1. Create your branch (first time only)

Replace `yourname` with your branch name from the table above.

```bash
git checkout -b yourname
git push -u origin yourname
```

### 2. Every time you start working

```bash
git checkout yourname
git pull origin main
```

`git pull origin main` brings the latest merged work from the team into your branch. Never skip it, otherwise your branch drifts away from `main` and you will get conflicts.

### 3. Work only inside your own folder and files

Do not edit files that belong to someone else's task.

### 4. Save and push your work

```bash
git add .
git commit -m "Short description of what you did"
git push
```

### 5. Ask for a merge

When you finish a piece of work, tell the project owner. She opens a Pull Request from your branch to `main`, reviews the changes under Files changed, and merges it. Do not delete your branch after the merge, you will keep using it.

### 6. After your work is merged

```bash
git checkout yourname
git pull origin main
```

## Rules

1. Never push directly to `main`.
2. Always run `git pull origin main` before you start working.
3. Do not commit large files (trained models, big datasets). Upload them to Kaggle or Hugging Face and put the link in this README.
4. Notebooks cause conflicts when two people edit the same file. Name your notebooks with your name, for example `02_preprocessing_janna.ipynb`, and do not edit someone else's notebook.
5. Write clear commit messages that say what changed.
6. If you get a merge conflict and are not sure what to do, stop and ask before forcing anything.



- Dataset: (add link here)
- Trained model: (add link here)
- Kaggle notebook: (add link here)
