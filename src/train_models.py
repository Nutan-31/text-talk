"""Step 2: Compare ML algorithms for intent classification, keep the best one.

Model selection uses 5-fold cross-validation on the TRAIN set only.
The TEST set is used at the end for the reported numbers, the confidence-threshold
table and the error analysis (so the 0.40 threshold is mildly test-informed).

Usage: python3 -I src/train_models.py <data_dir> <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

data_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(data_dir / "train.csv")
test = pd.read_csv(data_dir / "test.csv")
X_tr, y_tr = train.text.str.lower(), train.category
X_te, y_te = test.text.str.lower(), test.category


def word_tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)


def word_char_tfidf():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])


candidates = {
    "Complement NB (word tf-idf)": Pipeline([("f", word_tfidf()), ("c", ComplementNB(alpha=0.3))]),
    "Linear SVM (word tf-idf)": Pipeline([("f", word_tfidf()), ("c", LinearSVC(C=1.0))]),
    "Logistic Regression (word+char)": Pipeline([
        ("f", word_char_tfidf()), ("c", LogisticRegression(C=30, max_iter=300))]),
    "Linear SVM (word+char)": Pipeline([("f", word_char_tfidf()), ("c", LinearSVC(C=1.0))]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, pipe in candidates.items():
    t0 = time.time()
    res = cross_validate(pipe, X_tr, y_tr, cv=cv, n_jobs=-1,
                         scoring={"acc": "accuracy", "f1": "f1_macro"})
    row = {"model": name,
           "cv_accuracy": res["test_acc"].mean(), "cv_acc_std": res["test_acc"].std(),
           "cv_macro_f1": res["test_f1"].mean(), "cv_seconds": time.time() - t0}
    rows.append(row)
    print(f"{name:34s} CV acc={row['cv_accuracy']:.4f} (+/-{row['cv_acc_std']:.4f}) "
          f"macro-F1={row['cv_macro_f1']:.4f}  [{row['cv_seconds']:.0f}s]", flush=True)

cv_df = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
best_name = cv_df.iloc[0]["model"]
print("\nBest by CV macro-F1:", best_name)

# Small C sweep for the winner family if it is a linear SVM (cheap, CV only)
best_pipe = candidates[best_name]
if "SVM" in best_name:
    feats = "word+char" if "char" in best_name else "word"
    sweep = {}
    for C in [0.3, 0.5, 1.0, 2.0, 5.0]:
        mk = word_char_tfidf if feats == "word+char" else word_tfidf
        p = Pipeline([("f", mk()), ("c", LinearSVC(C=C))])
        r = cross_validate(p, X_tr, y_tr, cv=cv, n_jobs=-1, scoring="f1_macro")
        sweep[C] = r["test_score"].mean()
        print(f"  C={C:<4} CV macro-F1={sweep[C]:.4f}", flush=True)
    bestC = max(sweep, key=sweep.get)
    mk = word_char_tfidf if feats == "word+char" else word_tfidf
    best_pipe = Pipeline([("f", mk()), ("c", LinearSVC(C=bestC))])
    print("  chosen C =", bestC)

# ---- Final evaluation on the held-out test set (once) ----
results = {}
for name, pipe in candidates.items():
    fitted = pipe.fit(X_tr, y_tr)
    pred = fitted.predict(X_te)
    results[name] = {"test_accuracy": accuracy_score(y_te, pred),
                     "test_macro_f1": f1_score(y_te, pred, average="macro")}
print("\nTest-set results (all candidates, default hyperparameters):")
for k, v in results.items():
    print(f"  {k:34s} acc={v['test_accuracy']:.4f}  macro-F1={v['test_macro_f1']:.4f}")

# Final model. Logistic Regression already outputs probabilities, so use it as is.
# A margin-based model (SVM) would need calibration to give usable confidences.
if "Logistic" in best_name:
    final = best_pipe
else:
    final = Pipeline([("f", best_pipe.named_steps["f"]),
                      ("c", CalibratedClassifierCV(best_pipe.named_steps["c"], cv=3, method="sigmoid"))])
final.fit(X_tr, y_tr)
proba = final.predict_proba(X_te)
pred = final.classes_[proba.argmax(1)]
conf = proba.max(1)
final_acc = accuracy_score(y_te, pred)
final_f1 = f1_score(y_te, pred, average="macro")
print(f"\nFINAL model test acc={final_acc:.4f}  macro-F1={final_f1:.4f}")

# Confidence vs correctness - this drives the "I didn't understand" threshold in the pipeline
correct = pred == y_te.values
thr_report = []
for thr in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6]:
    keep = conf >= thr
    thr_report.append({"threshold": thr, "coverage": float(keep.mean()),
                       "accuracy_on_answered": float(correct[keep].mean())})
print("\nConfidence threshold trade-off:")
for r in thr_report:
    print(f"  thr={r['threshold']:.1f}  answered={r['coverage']:.1%}  accuracy on answered={r['accuracy_on_answered']:.1%}")

# Latency per single query (matters for a speech pipeline)
t0 = time.time()
for q in X_te.iloc[:200]:
    final.predict_proba([q])
lat_ms = (time.time() - t0) / 200 * 1000
print(f"\nmean single-query latency: {lat_ms:.1f} ms")

# Error analysis: most confused intent pairs
cm = confusion_matrix(y_te, pred, labels=final.classes_)
np.fill_diagonal(cm, 0)
pairs = []
for i, j in zip(*np.nonzero(cm)):
    pairs.append((int(cm[i, j]), final.classes_[i], final.classes_[j]))
pairs.sort(reverse=True)
print("\nTop confused intent pairs (true -> predicted):")
for n, a, b in pairs[:8]:
    print(f"  {n:2d}x  {a}  ->  {b}")

top = pairs[:10]
fig, ax = plt.subplots(figsize=(9, 4.5))
labels = [f"{a}\n-> {b}" for _, a, b in top][::-1]
ax.barh(labels, [n for n, _, _ in top][::-1], color="#c0392b")
ax.set_xlabel("Misclassified test queries")
ax.set_title("Most confused intent pairs")
ax.tick_params(axis="y", labelsize=7)
fig.tight_layout()
fig.savefig(out_dir / "top_confusions.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
names = list(cv_df.model)[::-1]
ax.barh(names, [cv_df.set_index("model").loc[n, "cv_macro_f1"] for n in names], color="#3b6ea8")
ax.set_xlim(0.8, 1.0)
ax.set_xlabel("5-fold CV macro-F1 (train set)")
ax.set_title("Algorithm comparison")
fig.tight_layout()
fig.savefig(out_dir / "model_comparison.png", dpi=150)
plt.close(fig)

# ---- Save artefacts ----
joblib.dump(final, out_dir / "intent_model.joblib")
summary = {
    "chosen_model": best_name,
    "cv_table": cv_df.round(4).to_dict(orient="records"),
    "test_all_candidates": results,
    "final_test_accuracy": final_acc,
    "final_test_macro_f1": final_f1,
    "threshold_tradeoff": thr_report,
    "latency_ms": lat_ms,
    "top_confusions": [{"count": n, "true": a, "pred": b} for n, a, b in pairs[:10]],
}
(out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
print("\nsaved model + metrics to", out_dir)
