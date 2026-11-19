"""Step 1: Explore the Banking77 intent dataset.

Usage: python3 -I src/eda.py <data_dir> <out_dir>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

data_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(data_dir / "train.csv")
test = pd.read_csv(data_dir / "test.csv")

print("train shape:", train.shape, "| test shape:", test.shape)
print("missing values (train):", int(train.isna().sum().sum()))
print("duplicate texts (train):", int(train.text.duplicated().sum()))
print("n classes (train/test):", train.category.nunique(), test.category.nunique())
print("classes only in test:", set(test.category) - set(train.category))

counts = train.category.value_counts()
print("\nclass balance (train): min=%d max=%d mean=%.1f median=%d std=%.1f"
      % (counts.min(), counts.max(), counts.mean(), counts.median(), counts.std()))
print("imbalance ratio max/min: %.1f" % (counts.max() / counts.min()))
print("smallest classes:\n", counts.tail(5).to_string())
print("largest classes:\n", counts.head(5).to_string())

train["n_words"] = train.text.str.split().str.len()
train["n_chars"] = train.text.str.len()
print("\nwords per query:\n", train.n_words.describe().round(2).to_string())
print("share of queries > 30 words: %.2f%%" % (100 * (train.n_words > 30).mean()))

# Test-set classes are balanced (40 per class) - useful to know for metric choice
print("\ntest per-class count: min=%d max=%d" % (test.category.value_counts().min(),
                                               test.category.value_counts().max()))

# Overlap between train and test texts (leakage check)
overlap = set(train.text) & set(test.text)
print("exact text overlap train/test:", len(overlap))

# ---- Plots ----
fig, ax = plt.subplots(figsize=(11, 4.2))
counts.plot.bar(ax=ax, width=0.85, color="#3b6ea8")
ax.set_xticks([])
ax.set_xlabel("77 intent classes (sorted by size)")
ax.set_ylabel("Training examples")
ax.set_title("Class balance in the training set")
ax.axhline(counts.mean(), color="#c0392b", ls="--", lw=1, label=f"mean = {counts.mean():.0f}")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(out_dir / "class_balance.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(train.n_words, bins=range(0, int(train.n_words.max()) + 2, 2), color="#3b6ea8")
ax.set_xlabel("Words per query")
ax.set_ylabel("Number of queries")
ax.set_title("Query length distribution")
ax.axvline(train.n_words.median(), color="#c0392b", ls="--", lw=1,
           label=f"median = {train.n_words.median():.0f}")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(out_dir / "query_length.png", dpi=150)
plt.close(fig)

print("\nsaved plots to", out_dir)
