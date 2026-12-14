"""TF-IDF + Logistic Regression: the classical baseline of the LABR project (course requirement).

Rules followed here
  * Logistic Regression is the classifier (multinomial, L2 penalty = scikit-learn default). No other classifier is used.
  * The TF-IDF vocabulary and IDF weights are fitted on the TRAIN file only.
  * Input column: `text_baseline` (the normalized text, see data/README.md). Same official files as every Transformer
    (data/processed/{train,val,test}.csv, checked with checksums.json). No new split, no extra cleaning.
  * Hyper-parameters (feature set and C) are chosen on the VALIDATION file only, by macro F1.
  * The test file is read once, by `evaluate_on_test`, after the choice is frozen. The final model is trained on train only
    (not train + val), as the Transformers are.

Run everything (grid, final fit, test, files):   python src/tfidf_lr_baseline.py
Only the validation grid, no test file read:      python src/tfidf_lr_baseline.py --val-only
The notebook notebooks/01_TFIDF_LR_Baseline.ipynb calls the same functions and shows the outputs.
"""
import argparse, json, sys, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import shared_utils as su

TEXT_COLUMN = "text_baseline"
# Feature sets tried on the validation file. All use sublinear tf, min_df=2, and split on whitespace so that the
# punctuation tokens that text_baseline keeps (for example "!") stay as features.
FEATURE_SETS = {
    "word 1-gram": {"word": (1, 1)},
    "word 1-2-gram": {"word": (1, 2)},
    "word 1-2-gram + char 2-5-gram": {"word": (1, 2), "char": (2, 5)},
}
C_GRID = [0.1, 0.3, 1, 3, 10, 30]
LR_SETTINGS = {"solver": "lbfgs", "max_iter": 2000, "class_weight": None, "random_state": su.SEED}
TFIDF_SETTINGS = {"sublinear_tf": True, "min_df": 2, "lowercase": False, "token_pattern": r"\S+"}


class TfidfFeatures:
    """Word (and optionally character) TF-IDF. fit() uses the training texts only."""

    def __init__(self, word=(1, 1), char=None):
        self.word, self.char = tuple(word), (tuple(char) if char else None)
        self.vecs = [TfidfVectorizer(ngram_range=self.word, **TFIDF_SETTINGS)]
        if self.char:
            self.vecs.append(TfidfVectorizer(analyzer="char_wb", ngram_range=self.char, sublinear_tf=True, min_df=2, lowercase=False))

    def fit(self, texts):
        for v in self.vecs:
            v.fit(texts)
        return self

    def transform(self, texts):
        mats = [v.transform(texts) for v in self.vecs]
        return mats[0] if len(mats) == 1 else hstack(mats).tocsr()

    def feature_names(self):
        names = []
        for kind, v in zip(("word", "char"), self.vecs):
            names += [f"{kind}:{n}" for n in v.get_feature_names_out()]
        return np.array(names)


def new_lr(C):
    return LogisticRegression(C=C, **LR_SETTINGS)


def validation_grid(train, val, feature_sets=FEATURE_SETS, c_grid=C_GRID, verbose=True):
    """Fit on train, score on validation for every (feature set, C). The test file is not needed and not touched."""
    rows = []
    for fs_name, spec in feature_sets.items():
        t0 = time.time()
        feats = TfidfFeatures(**spec).fit(train[TEXT_COLUMN])          # IDF from train only
        Xtr, Xva = feats.transform(train[TEXT_COLUMN]), feats.transform(val[TEXT_COLUMN])
        tfidf_s = time.time() - t0
        for C in c_grid:
            t1 = time.time()
            clf = new_lr(C).fit(Xtr, train["label"])
            pred = clf.predict(Xva)
            m = su.compute_metrics(val["label"].to_numpy(), pred)
            tr_pred = clf.predict(Xtr)
            rows.append({"feature_set": fs_name, "C": C, "n_features": Xtr.shape[1],
                         "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"],
                         "train_macro_f1": su.compute_metrics(train["label"].to_numpy(), tr_pred)["macro_f1"],
                         "fit_seconds": round(time.time() - t1, 1)})
            if verbose:
                print(f"{fs_name:32s} C={C:<5} features={Xtr.shape[1]:>7}  val macro F1={m['macro_f1']:.4f}  ({rows[-1]['fit_seconds']}s)", flush=True)
    return pd.DataFrame(rows)


def select_best(grid):
    """Highest validation macro F1. A tie goes to the smaller feature set, then the smaller C (more regularisation)."""
    order = {n: i for i, n in enumerate(FEATURE_SETS)}
    g = grid.assign(_o=grid["feature_set"].map(order)).sort_values(["val_macro_f1", "_o", "C"], ascending=[False, True, True])
    best = g.iloc[0]
    return {"feature_set": best["feature_set"], "C": float(best["C"]), "val_macro_f1": float(best["val_macro_f1"])}


def fit_final(train, best):
    """Fit the selected TF-IDF + Logistic Regression on the training file only. Returns (features, classifier, seconds)."""
    t0 = time.time()
    feats = TfidfFeatures(**FEATURE_SETS[best["feature_set"]]).fit(train[TEXT_COLUMN])
    clf = new_lr(best["C"]).fit(feats.transform(train[TEXT_COLUMN]), train["label"])
    return feats, clf, time.time() - t0


def top_features(feats, clf, k=20):
    """Largest positive Logistic Regression weights per class (a built-in explanation of the baseline)."""
    names, rows = feats.feature_names(), []
    for c, label in enumerate(su.LABEL_NAMES):
        for rank, j in enumerate(np.argsort(clf.coef_[c])[::-1][:k], 1):
            rows.append({"class": label, "rank": rank, "feature": names[j], "weight": float(clf.coef_[c][j])})
    return pd.DataFrame(rows)


def evaluate_on_test(feats, clf, best, grid_seconds, train_seconds, val_metrics, root=ROOT, data_dir=None, results_dir=None):
    """The only place where the test file is read. Predicts, times the prediction, saves metrics + predictions + model."""
    data_dir = Path(data_dir or root / "data/processed")
    results_dir = Path(results_dir or root / "results/metrics")
    test = su.load_shared_splits(data_dir, splits=("test",))["test"]
    texts = test[TEXT_COLUMN]
    times = []
    for _ in range(3):                                   # vectorise + predict the whole test file, median of 3 runs
        t0 = time.time(); pred = clf.predict(feats.transform(texts)); times.append(time.time() - t0)
    infer_s = float(np.median(times))
    model_path = root / "models" / "TFIDF_LR.joblib"
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump({"features": feats, "classifier": clf, "text_column": TEXT_COLUMN}, model_path, compress=3)
    cfg = {"checkpoint": "TfidfVectorizer + LogisticRegression (scikit-learn)", "text_column": TEXT_COLUMN,
           "feature_set": best["feature_set"], "C": best["C"], "tfidf": {k: str(v) for k, v in TFIDF_SETTINGS.items()},
           "logistic_regression": {k: str(v) for k, v in LR_SETTINGS.items()}, "seed": su.SEED,
           "fitted_on": "train.csv only", "selection": "validation macro F1 over feature sets x C (results/tuning/TFIDF_LR_validation_grid.csv)",
           "n_features": int(clf.coef_.shape[1]), "grid_seconds": round(grid_seconds, 1)}
    result = su.evaluate_and_save(
        su.BASELINE_NAME, test["label"].to_numpy(), pred, test_ids=test["id"].to_numpy(),
        model_size_mb=model_path.stat().st_size / 1e6, n_parameters=int(clf.coef_.size + clf.intercept_.size),
        train_seconds=train_seconds, inference_ms_per_review=infer_s / len(pred) * 1000,
        notes="TF-IDF + Logistic Regression on text_baseline, fitted on train, chosen on validation. Timings: CPU "
              "(scikit-learn, whole test file in one call), not comparable with the Colab T4 GPU timings of the Transformers.",
        results_dir=results_dir, data_dir=data_dir, config=cfg, val_metrics=val_metrics, near_duplicate_flags=root / "analysis")
    (root / "models" / "TFIDF_LR_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return result, pred, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-only", action="store_true", help="run the validation grid only; do not read the test file")
    args = ap.parse_args()
    data_dir = ROOT / "data/processed"
    d = su.load_shared_splits(data_dir, splits=("train", "val"))                 # verifies the checksums
    train, val = d["train"], d["val"]
    print(f"train {len(train)}  val {len(val)}  (text column: {TEXT_COLUMN})")
    t0 = time.time(); grid = validation_grid(train, val); grid_seconds = time.time() - t0
    best = select_best(grid)
    print("selected on validation:", best)
    if args.val_only:
        return
    tuning = ROOT / "results" / "tuning"; tuning.mkdir(parents=True, exist_ok=True)
    grid.to_csv(tuning / "TFIDF_LR_validation_grid.csv", index=False)
    feats, clf, train_seconds = fit_final(train, best)
    val_pred = clf.predict(feats.transform(val[TEXT_COLUMN]))
    val_metrics = su.compute_metrics(val["label"].to_numpy(), val_pred)
    result, pred, test = evaluate_on_test(feats, clf, best, grid_seconds, train_seconds, val_metrics)
    expl = ROOT / "results" / "explainability"; expl.mkdir(parents=True, exist_ok=True)
    top_features(feats, clf).to_csv(expl / "TFIDF_LR_top_features.csv", index=False, encoding="utf-8")
    su.validate_result_file(ROOT / "results/metrics/TFIDF_LR.json", data_dir)
    print("test macro F1 %.4f  accuracy %.4f" % (result["metrics"]["macro_f1"], result["metrics"]["accuracy"]))


if __name__ == "__main__":
    main()
