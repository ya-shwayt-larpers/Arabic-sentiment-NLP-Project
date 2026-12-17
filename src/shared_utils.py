"""shared_utils.py - shared loading, evaluation and analysis code for the LABR project (all six Transformer notebooks).

Every model notebook must use these functions so that all models use the same data, the same metrics and the same
result schema. The project has two kinds of models:
  * the classical baseline TF-IDF + Logistic Regression (src/tfidf_lr_baseline.py, notebooks/01_TFIDF_LR_Baseline.ipynb),
    named BASELINE_NAME below; and
  * six fine-tuned Transformers (EXPECTED_MODELS).
TF-IDF is additionally used (fitted on train only) for near-duplicate detection (src/make_near_duplicate_flags.py).
Default paths assume the project layout: data/processed, results/metrics, results/predictions, analysis.

Quick start (Transformer notebook):

    from shared_utils import (load_shared_splits, evaluate_and_save, trainer_compute_metrics,
                              verify_label_mapping, token_length_report, LABEL_NAMES, NUM_CLASSES)
    data = load_shared_splits("data/processed")  # verifies SHA-256 checksums; returns {"train","val","test"} DataFrames
    train, val = data["train"], data["val"]      # use val for tuning / early stopping / model selection
    texts, labels = train["text"].tolist(), train["label"].tolist()   # column `text` + your OWN tokenizer
    ...
    # only AFTER the configuration is frozen (test = the complete original test set, 2,873 reviews):
    test = load_shared_splits("data/processed", splits=("test",))["test"]
    evaluate_and_save("AraBERT", test["label"].values, test_predictions, test_ids=test["id"].values, ...)
"""
import hashlib, json, os, re, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
LABEL_NAMES = ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"]
NUM_CLASSES = len(LABEL_NAMES)
SHARED_COLUMNS = ["id", "text", "text_baseline", "label", "label_name"]
# The six Transformer models of the team (exact names used in the results files and the comparison table).
EXPECTED_MODELS = ["AraBERT", "MARBERT", "CAMeLBERT", "DistilBERT", "Multilingual BERT", "XLM-R"]
# The mandatory classical baseline (TF-IDF features + Logistic Regression). It is NOT one of the six Transformers.
BASELINE_NAME = "TF-IDF + Logistic Regression"
_FILE_ALIASES = {BASELINE_NAME: "TFIDF_LR"}          # file stem used for its metrics / predictions files
DATA_DIR_DEFAULT = "data/processed"
RESULTS_DIR_DEFAULT = "results/metrics"
TRAIN_SEEDS_NOTE = "seed=42 for every model"
NEAR_DUP_THRESHOLDS = (0.80, 0.90, 0.95)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_shared_splits(data_dir=DATA_DIR_DEFAULT, splits=("train", "val", "test"), verify=True):
    """Load the shared CSV files. Raises if a checksum does not match checksums.json."""
    data_dir = Path(data_dir)
    checks = json.loads((data_dir / "checksums.json").read_text(encoding="utf-8"))["files"] if verify else {}
    out = {}
    for name in splits:
        path = data_dir / f"{name}.csv"
        if verify and sha256_file(path) != checks[f"{name}.csv"]:
            raise ValueError(f"{path} does not match checksums.json - do not use a modified copy of the shared data.")
        df = pd.read_csv(path, dtype={"text": str, "text_baseline": str, "label_name": str},
                         keep_default_na=False, encoding="utf-8")
        assert list(df.columns) == SHARED_COLUMNS, df.columns
        out[name] = df
    return out


def metrics_from_confusion(cm):
    """All headline metrics from a confusion matrix (rows = true label, columns = predicted label)."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    prec = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    n = cm.sum()
    k = np.arange(cm.shape[0])
    dist = np.abs(k[:, None] - k[None, :])
    return {"accuracy": tp.sum() / n,
            "macro_precision": prec.mean(), "macro_recall": rec.mean(), "macro_f1": f1.mean(),
            "weighted_precision": (prec * support).sum() / n, "weighted_recall": (rec * support).sum() / n,
            "weighted_f1": (f1 * support).sum() / n,
            "mae_stars": (cm * dist).sum() / n, "within_1_star": cm[dist <= 1].sum() / n}


def confusion(y_true, y_pred, k=NUM_CLASSES):
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def compute_metrics(y_true, y_pred):
    """Metrics used for ALL models (same function everywhere)."""
    return {k: float(v) for k, v in metrics_from_confusion(confusion(y_true, y_pred)).items()}


def per_class_table(y_true, y_pred):
    cm = confusion(y_true, y_pred).astype(float)
    tp, support, predicted = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    prec = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return pd.DataFrame({"label": range(NUM_CLASSES), "label_name": LABEL_NAMES, "precision": prec, "recall": rec,
                         "f1": f1, "support": support.astype(int)})


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=SEED, alpha=0.05):
    """Percentile bootstrap CIs (resampling test reviews with replacement) for the headline metrics."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    draws = {k: [] for k in ["accuracy", "macro_f1", "weighted_f1", "mae_stars", "within_1_star"]}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = metrics_from_confusion(confusion(y_true[idx], y_pred[idx]))
        for k in draws:
            draws[k].append(m[k])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: [float(np.percentile(v, lo)), float(np.percentile(v, hi))] for k, v in draws.items()}


def trainer_compute_metrics(eval_pred):
    """`compute_metrics` for the Hugging Face Trainer (identical for all six models).
    Keys: accuracy, precision/recall/f1 (= MACRO, `f1` is the key for metric_for_best_model="f1"), weighted_f1."""
    logits, labels = eval_pred
    m = compute_metrics(labels, np.argmax(logits, axis=-1))
    return {"accuracy": round(m["accuracy"], 4), "precision": round(m["macro_precision"], 4),
            "recall": round(m["macro_recall"], 4), "f1": round(m["macro_f1"], 4), "weighted_f1": round(m["weighted_f1"], 4)}


# ----------------------------------------------------------------------------------------------------------
# Label mapping check (uses train/val only, never the test set)
# ----------------------------------------------------------------------------------------------------------
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_X_OF_5 = re.compile(r"(?<!\d)([1-5])\s*(?:/|من)\s*5(?!\d)")
# Transparent mini-lexicons (diacritic-free, as in `text_baseline`); evidence only, not a proof.
_POS_WORDS = ["رائع", "ممتاز", "جميل", "احببت", "استمتعت", "اروع", "افضل", "تحفه"]
_NEG_WORDS = ["ممل", "سيء", "اسوا", "ضعيف", "تافه", "فاشل", "لم يعجبني", "مضيعه"]


def verify_label_mapping(dfs, label_names=LABEL_NAMES):
    """Check the label mapping on the given DataFrames (pass train and val; NOT test).
    Returns a dict. Hard checks raise AssertionError; the data evidence is reported, never invented.
    What this CANNOT prove: that label = stars - 1 in the ORIGINAL LABR release (the raw file has no star column)."""
    df = pd.concat(dfs, ignore_index=True)
    assert set(df["label"].unique()) == set(range(len(label_names))), "unexpected label values"
    assert (df["label"].map(dict(enumerate(label_names))) == df["label_name"]).all(), "label and label_name disagree"
    txt = df["text_baseline"].str.translate(_AR_DIGITS)
    mentions = [(int(m.group(1)), int(l)) for t, l in zip(df["text"].str.translate(_AR_DIGITS), df["label"])
                for m in [_X_OF_5.search(t)] if m]
    rates = {}
    for name, words in (("positive_word_rate_%", _POS_WORDS), ("negative_word_rate_%", _NEG_WORDS)):
        pat = "|".join(map(re.escape, words))
        rates[name] = [round(float(txt[df["label"] == k].str.contains(pat, regex=True).mean() * 100), 1) for k in range(len(label_names))]

    def spearman(v):
        r = pd.Series(v).rank().to_numpy(); k = np.arange(len(v)) + 1.0
        return float(np.corrcoef(r, k)[0, 1])
    return {"n_reviews": int(len(df)), "mapping_consistent": True,
            "explicit_x_of_5_mentions": len(mentions),
            "x_of_5_equals_label_plus_1": int(sum(x == l + 1 for x, l in mentions)),
            "x_of_5_within_1_star": int(sum(abs(x - (l + 1)) <= 1 for x, l in mentions)),
            "word_rates_by_label": rates,
            "spearman_positive_words_vs_label": spearman(rates["positive_word_rate_%"]),
            "spearman_negative_words_vs_label": spearman(rates["negative_word_rate_%"]),
            "not_verifiable_here": "label = stars - 1 against the original LABR release (raw file has no star column)"}


# ----------------------------------------------------------------------------------------------------------
# Token lengths with a model's own tokenizer, and the MAX_LEN recommendation
# ----------------------------------------------------------------------------------------------------------
def token_length_report(tokenizer, texts, candidates=(128, 192, 256, 384, 512), max_truncated_pct=5.0, batch_size=1000):
    """Real token lengths (incl. [CLS]/[SEP]) of `texts` with `tokenizer`, no truncation.
    Rule: recommended MAX_LEN = the smallest candidate that cuts at most `max_truncated_pct` % of the reviews
    (if none does, the largest candidate). Pass TRAIN texts only."""
    texts = list(texts); lengths = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], add_special_tokens=True, truncation=False, verbose=False)
        lengths.extend(len(x) for x in enc["input_ids"])
    L = np.asarray(lengths)
    trunc = {int(c): float((L > c).mean() * 100) for c in candidates}
    rec = next((int(c) for c in sorted(candidates) if trunc[int(c)] <= max_truncated_pct), int(max(candidates)))
    return {"n_reviews": int(len(L)), "mean": float(L.mean()), "median": float(np.median(L)),
            "p90": float(np.percentile(L, 90)), "p95": float(np.percentile(L, 95)), "p99": float(np.percentile(L, 99)),
            "max": int(L.max()), "truncated_pct_at": trunc, "rule": f"smallest candidate with <= {max_truncated_pct}% truncated",
            "recommended_max_len": rec, "model_max_length": int(getattr(tokenizer, "model_max_length", 0) or 0)}, L


# ----------------------------------------------------------------------------------------------------------
# Near-duplicate sensitivity analysis (reporting only; never changes data or the test split)
# ----------------------------------------------------------------------------------------------------------
def load_near_duplicate_flags(analysis_dir="analysis", data_dir=DATA_DIR_DEFAULT):
    """Load analysis/near_duplicate_flags.csv and check it was made from exactly the current shared data."""
    meta = json.loads((Path(analysis_dir) / "near_duplicate_flags_meta.json").read_text(encoding="utf-8"))
    ref = json.loads((Path(data_dir) / "checksums.json").read_text(encoding="utf-8"))["files"]
    if any(meta["data_sha256"][f] != ref[f] for f in ("train.csv", "val.csv", "test.csv")):
        raise ValueError("near_duplicate_flags were made from different data files - regenerate them.")
    return pd.read_csv(Path(analysis_dir) / "near_duplicate_flags.csv")


def near_duplicate_sensitivity(test_ids, y_true, y_pred, flags, thresholds=NEAR_DUP_THRESHOLDS, n_boot=1000, seed=SEED):
    """Re-score the SAME predictions on test subsets. The full test set stays the primary result.
    For every threshold t: test reviews whose max TF-IDF cosine to a TRAIN review is >= t are 'flagged'.
      * excluded_flagged : all other test reviews (full-test minus flagged), with macro F1 bootstrap CI
      * flagged_only     : accuracy only (too few reviews for macro metrics)
    Returns a list of row dicts (JSON-serialisable)."""
    test_ids = np.asarray(test_ids); y_true = np.asarray(y_true, dtype=int); y_pred = np.asarray(y_pred, dtype=int)
    f = flags[flags["split"] == "test"].set_index("id")
    missing = set(test_ids) - set(f.index)
    if missing:
        raise ValueError(f"{len(missing)} test ids have no near-duplicate flag")
    sim = f.loc[test_ids, "max_sim_train"].to_numpy()
    same = f.loc[test_ids, "same_label_as_nearest"].to_numpy()
    full = compute_metrics(y_true, y_pred)
    rows = [{"subset": "full_test (primary)", "threshold": None, "n": int(len(y_true)), "n_flagged": 0,
             "accuracy": full["accuracy"], "macro_precision": full["macro_precision"], "macro_recall": full["macro_recall"],
             "macro_f1": full["macro_f1"], "macro_f1_ci_95": bootstrap_ci(y_true, y_pred, n_boot, seed)["macro_f1"],
             "delta_macro_f1_vs_full": 0.0}]
    for t in thresholds:
        fl = sim >= t; keep = ~fl
        m = compute_metrics(y_true[keep], y_pred[keep])
        rows.append({"subset": f"excluded_flagged (cos>={t:.2f})", "threshold": float(t), "n": int(keep.sum()), "n_flagged": int(fl.sum()),
                     "accuracy": m["accuracy"], "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                     "macro_f1": m["macro_f1"], "macro_f1_ci_95": bootstrap_ci(y_true[keep], y_pred[keep], n_boot, seed)["macro_f1"],
                     "delta_macro_f1_vs_full": m["macro_f1"] - full["macro_f1"]})
        rows.append({"subset": f"flagged_only (cos>={t:.2f})", "threshold": float(t), "n": int(fl.sum()), "n_flagged": int(fl.sum()),
                     "accuracy": float((y_true[fl] == y_pred[fl]).mean()) if fl.any() else None,
                     "n_flagged_same_label_as_train_twin": int(same[fl].sum()), "note": "too few reviews for macro metrics"})
    return rows


# ----------------------------------------------------------------------------------------------------------
# Saving and collecting results (same schema for all six models)
# ----------------------------------------------------------------------------------------------------------
def _safe_name(model_name):
    if model_name in _FILE_ALIASES:
        return _FILE_ALIASES[model_name]
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in model_name)


def save_predictions(model_name, test_ids, y_true, y_pred, results_dir="results/predictions"):
    out = Path(results_dir); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": np.asarray(test_ids), "label": np.asarray(y_true, dtype=int),
                  "prediction": np.asarray(y_pred, dtype=int)}).to_csv(out / f"{_safe_name(model_name)}_test_predictions.csv", index=False)


def evaluate_and_save(model_name, y_true, y_pred, model_size_mb=None, n_parameters=None, train_seconds=None,
                      inference_ms_per_review=None, notes="", results_dir=RESULTS_DIR_DEFAULT, data_dir=DATA_DIR_DEFAULT,
                      n_boot=1000, test_ids=None, config=None, val_metrics=None, near_duplicate_flags="analysis"):
    """Compute the shared metrics on the COMPLETE test set and save them in the common JSON schema.

    Required for the primary result: model_name, y_true, y_pred (all 2,873 test reviews, in test.csv order).
    Optional (stored when given): test_ids (checked against test.csv; enables the near-duplicate sensitivity analysis and
    the predictions file), config (checkpoint, max_len, lr, batch size, epochs, best epoch ...), val_metrics (validation scores
    of the selected epoch). Old calls without the optional arguments still work."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    checks = json.loads((Path(data_dir) / "checksums.json").read_text(encoding="utf-8"))["files"]
    test_ref = load_shared_splits(data_dir, splits=("test",))["test"]
    if len(y_true) != len(test_ref):
        raise ValueError(f"evaluate_and_save needs the COMPLETE test set ({len(test_ref)} reviews), got {len(y_true)}")
    if not np.array_equal(y_true, test_ref["label"].to_numpy()):
        raise ValueError("y_true does not match the labels of test.csv (wrong order or wrong split?)")
    if len(y_pred) != len(y_true) or not set(np.unique(y_pred)) <= set(range(NUM_CLASSES)):
        raise ValueError("y_pred must have one class index 0-4 per test review")
    result = {"schema_version": 2, "model_name": model_name, "split": "test", "n_samples": int(len(y_true)),
              "metrics": compute_metrics(y_true, y_pred),
              "bootstrap_ci_95": bootstrap_ci(y_true, y_pred, n_boot=n_boot),
              "per_class": per_class_table(y_true, y_pred).to_dict(orient="records"),
              "confusion_matrix": confusion(y_true, y_pred).tolist(),
              "model_size_mb": model_size_mb, "n_parameters": n_parameters, "train_seconds": train_seconds,
              "inference_ms_per_review": inference_ms_per_review, "notes": notes,
              "config": config or {}, "val_metrics": val_metrics or {},
              "data_checksums": {f: checks[f] for f in ["train.csv", "val.csv", "test.csv"]}}
    if test_ids is not None:
        test_ids = np.asarray(test_ids)
        if not np.array_equal(test_ids, test_ref["id"].to_numpy()):
            raise ValueError("test_ids do not match the ids of test.csv (same order required)")
        try:
            flags = load_near_duplicate_flags(near_duplicate_flags, data_dir)
            result["near_duplicate_sensitivity"] = near_duplicate_sensitivity(test_ids, y_true, y_pred, flags, n_boot=n_boot)
        except FileNotFoundError:
            result["near_duplicate_sensitivity"] = "PENDING: analysis/near_duplicate_flags.csv not found"
        save_predictions(model_name, test_ids, y_true, y_pred, Path(results_dir).parent / "predictions")
    out = Path(results_dir); out.mkdir(parents=True, exist_ok=True)
    (out / (_safe_name(model_name) + ".json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


RESULT_COLUMNS = ["model", "type", "status", "accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high",
                  "weighted_f1", "mae_stars", "within_1_star", "model_size_mb", "n_parameters", "inference_ms_per_review", "train_seconds",
                  "max_len", "checkpoint"]


def collect_results(results_dir=RESULTS_DIR_DEFAULT, data_dir=DATA_DIR_DEFAULT, expected=EXPECTED_MODELS, baseline=BASELINE_NAME):
    """Final comparison table from the saved result files: the baseline first, then the six Transformers.
    A model without a result file gets the status 'pending' and empty numbers (never invented)."""
    ref = json.loads((Path(data_dir) / "checksums.json").read_text(encoding="utf-8"))["files"]
    found = {}
    for p in sorted(Path(results_dir).glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        found[r["model_name"]] = r
    names = ([baseline] if baseline else []) + list(expected)
    rows = []
    for name in names + [n for n in found if n not in names]:
        kind = "baseline" if name == baseline else "transformer"
        r = found.get(name)
        if r is None:
            rows.append({"model": name, "type": kind, "status": "pending"})
            continue
        same = all(r["data_checksums"].get(f) == ref[f] for f in ["train.csv", "val.csv", "test.csv"])
        m, ci = r["metrics"], r["bootstrap_ci_95"]
        cfg = r.get("config") or {}
        rows.append({"model": name, "type": kind, "status": "available" if same else "DATA CHECKSUM MISMATCH",
                     "accuracy": m["accuracy"], "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                     "macro_f1": m["macro_f1"], "macro_f1_ci_low": ci["macro_f1"][0], "macro_f1_ci_high": ci["macro_f1"][1],
                     "weighted_f1": m["weighted_f1"], "mae_stars": m["mae_stars"], "within_1_star": m["within_1_star"],
                     "model_size_mb": r["model_size_mb"], "n_parameters": r["n_parameters"],
                     "inference_ms_per_review": r["inference_ms_per_review"], "train_seconds": r["train_seconds"],
                     "max_len": cfg.get("max_len"), "checkpoint": cfg.get("checkpoint")})
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def collect_sensitivity(results_dir=RESULTS_DIR_DEFAULT, expected=EXPECTED_MODELS, threshold=0.90, baseline=BASELINE_NAME):
    """One row per model: macro F1 on the full test set vs. on the test set without near-duplicate reviews (cos >= threshold)."""
    rows = []
    for name in ([baseline] if baseline else []) + list(expected):
        p = Path(results_dir) / (_safe_name(name) + ".json")
        if not p.exists():
            rows.append({"model": name, "status": "pending"}); continue
        s = json.loads(p.read_text(encoding="utf-8")).get("near_duplicate_sensitivity")
        if not isinstance(s, list):
            rows.append({"model": name, "status": "no sensitivity analysis in result file"}); continue
        full = s[0]; ex = next(r for r in s if r["subset"].startswith("excluded_flagged") and abs(r["threshold"] - threshold) < 1e-9)
        rows.append({"model": name, "status": "available", "n_full": full["n"], "macro_f1_full": full["macro_f1"],
                     "n_without_flagged": ex["n"], "n_flagged": ex["n_flagged"], "macro_f1_without_flagged": ex["macro_f1"],
                     "delta_macro_f1": ex["delta_macro_f1_vs_full"]})
    return pd.DataFrame(rows)


def comparison_markdown(table):
    """Markdown results table (for README.md) from the output of collect_results."""
    def f(v, nd=4):
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"
    lines = ["| Model | Status | Accuracy | Macro precision | Macro recall | Macro F1 (95% CI) | Size (MB) | Inference (ms/review) |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        if r["status"] != "available":
            lines.append(f"| {r['model']} | {r['status']} | | | | | | |")
            continue
        ci = f"{f(r['macro_f1'])} ({f(r['macro_f1_ci_low'])}-{f(r['macro_f1_ci_high'])})"
        size = "" if pd.isna(r["model_size_mb"]) else f"{r['model_size_mb']:.1f}" if r["model_size_mb"] < 10 else f"{r['model_size_mb']:.0f}"
        inf = "" if pd.isna(r["inference_ms_per_review"]) else f"{r['inference_ms_per_review']:.2f}"
        lines.append(f"| {r['model']} | {r['status']} | {f(r['accuracy'])} | {f(r['macro_precision'])} | {f(r['macro_recall'])} | {ci} | {size} | {inf} |")
    return "\n".join(lines)


def validate_result_file(path, data_dir=DATA_DIR_DEFAULT):
    """Schema check for a model result JSON (run by every owner before pushing)."""
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    ref = json.loads((Path(data_dir) / "checksums.json").read_text(encoding="utf-8"))["files"]
    need = ["model_name", "split", "n_samples", "metrics", "bootstrap_ci_95", "per_class", "confusion_matrix", "data_checksums"]
    assert all(k in r for k in need), f"missing keys: {[k for k in need if k not in r]}"
    n_test = len(load_shared_splits(data_dir, splits=("test",))["test"])
    assert r["split"] == "test" and r["n_samples"] == n_test, f"result must be on the complete test set ({n_test} reviews)"
    allowed = [BASELINE_NAME] + EXPECTED_MODELS
    assert r["model_name"] in allowed, f"model_name must be one of {allowed}"
    assert all(r["data_checksums"][f] == ref[f] for f in ["train.csv", "val.csv", "test.csv"]), "different data files"
    assert np.asarray(r["confusion_matrix"]).sum() == r["n_samples"]
    return True


def build_zip(root, zip_path, folder_name, exclude_names=("labr_all.csv", "__pycache__", ".ipynb_checkpoints", ".DS_Store")):
    """Zip the project folder (without the raw dataset, caches or the zip itself) under one top-level folder."""
    root, zip_path = Path(root).resolve(), Path(zip_path).resolve()
    files = []
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_dir() or p.resolve() == zip_path or any(part in exclude_names for part in p.relative_to(root).parts):
                continue
            arc = f"{folder_name}/{p.relative_to(root).as_posix()}"
            z.write(p, arc)
            files.append(arc)
    return files
