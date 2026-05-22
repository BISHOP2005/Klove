"""
eda_analysis.py — Exploratory Data Analysis on the synthetic training dataset.

Generates analysis plots and prints statistical summaries.
Run with:
    python eda_analysis.py

Outputs saved to: eda_outputs/
"""

import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import ConfusionMatrixDisplay

OUTPUT_DIR = "eda_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("  AI Startup Idea Validator — Exploratory Data Analysis")
print("=" * 65)

# ─── Load / Generate Dataset ────────────────────────────────────────────────
from app.ml.predictor import _generate_training_data, FEATURE_COLUMNS, _load_or_train

print("\n[1/6] Generating synthetic startup dataset...")
df = _generate_training_data(n_samples=800)
print(f"  Dataset shape : {df.shape}")
print(f"  Class balance :\n{df['viable'].value_counts().to_string()}")

# ─── Basic Statistics ────────────────────────────────────────────────────────
print("\n[2/6] Feature Statistics:")
print(df[FEATURE_COLUMNS].describe().round(4).to_string())

# ─── Fig 1: Feature Distributions ────────────────────────────────────────────
print("\n[3/6] Plotting feature distributions...")
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle("Feature Distributions — Startup Viability Dataset", fontsize=14, fontweight="bold")

colors = ["#6C63FF", "#FF6584", "#43B97F", "#F7B731", "#4ECDC4", "#FF6B6B"]
for ax, col, color in zip(axes.flat, FEATURE_COLUMNS, colors):
    ax.hist(df[col], bins=30, color=color, alpha=0.75, edgecolor="white")
    ax.set_title(col.replace("_", " ").title(), fontsize=10)
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
out1 = os.path.join(OUTPUT_DIR, "01_feature_distributions.png")
plt.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out1}")

# ─── Fig 2: Correlation Heatmap ──────────────────────────────────────────────
print("[4/6] Plotting correlation heatmap...")
fig, ax = plt.subplots(figsize=(9, 7))
corr = df[FEATURE_COLUMNS + ["viable"]].corr()
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels([c.replace("_", "\n") for c in corr.columns], fontsize=9)
ax.set_yticklabels([c.replace("_", " ") for c in corr.columns], fontsize=9)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
# Annotate cells
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=15)
plt.tight_layout()
out2 = os.path.join(OUTPUT_DIR, "02_correlation_heatmap.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out2}")

# ─── Fig 3: Class Balance ─────────────────────────────────────────────────────
print("[5/6] Plotting class balance & model metrics...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Class balance pie
counts = df["viable"].value_counts()
axes[0].pie(
    counts,
    labels=["Not Viable", "Viable"],
    autopct="%1.1f%%",
    colors=["#FF6584", "#43B97F"],
    startangle=140,
    wedgeprops={"edgecolor": "white", "linewidth": 2}
)
axes[0].set_title("Class Balance: Viable vs Not-Viable", fontsize=12, fontweight="bold")

# Model comparison bar chart
lr, dt, knn, scaler, metrics = _load_or_train()
model_names = list(metrics.keys())
metric_keys = ["accuracy", "precision", "recall", "f1"]
x = np.arange(len(model_names))
width = 0.2

bar_colors = ["#6C63FF", "#43B97F", "#F7B731", "#FF6584"]
for i, (mk, color) in enumerate(zip(metric_keys, bar_colors)):
    vals = [metrics[mn][mk] for mn in model_names]
    axes[1].bar(x + i * width, vals, width, label=mk.title(), color=color, alpha=0.85)

axes[1].set_xticks(x + width * 1.5)
axes[1].set_xticklabels(model_names, fontsize=9)
axes[1].set_ylabel("Score")
axes[1].set_ylim(0, 1.1)
axes[1].set_title("ML Model Evaluation Metrics", fontsize=12, fontweight="bold")
axes[1].legend(fontsize=9)
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)

plt.tight_layout()
out3 = os.path.join(OUTPUT_DIR, "03_model_comparison.png")
plt.savefig(out3, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out3}")

# ─── Fig 4: Feature Importance (Decision Tree) ───────────────────────────────
print("[6/6] Plotting feature importances...")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# DT Feature Importances
fi = dt.feature_importances_
order = np.argsort(fi)
colors_fi = ["#6C63FF"] * len(order)
axes[0].barh([FEATURE_COLUMNS[i].replace("_", " ") for i in order], fi[order], color=colors_fi, alpha=0.85)
axes[0].set_title("Decision Tree Feature Importances", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Importance")
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)

# LR Coefficients
lr_coef = lr.coef_[0]
order_lr = np.argsort(lr_coef)
bar_colors_lr = ["#FF6584" if c < 0 else "#43B97F" for c in lr_coef[order_lr]]
axes[1].barh(
    [FEATURE_COLUMNS[i].replace("_", " ") for i in order_lr],
    lr_coef[order_lr],
    color=bar_colors_lr, alpha=0.85
)
axes[1].axvline(0, color="black", linewidth=0.8, linestyle="--")
axes[1].set_title("Logistic Regression Coefficients", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Coefficient Value")
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)

pos_patch = mpatches.Patch(color="#43B97F", label="Positive (supports viability)")
neg_patch = mpatches.Patch(color="#FF6584", label="Negative (reduces viability)")
axes[1].legend(handles=[pos_patch, neg_patch], fontsize=8)

plt.tight_layout()
out4 = os.path.join(OUTPUT_DIR, "04_feature_importance.png")
plt.savefig(out4, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out4}")

# ─── Print Full Metrics ──────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  Model Evaluation Report")
print("=" * 65)
for model_name, m in metrics.items():
    print(f"\n📊 {model_name}")
    print(f"   Accuracy  : {m['accuracy']:.4f}")
    print(f"   Precision : {m['precision']:.4f}")
    print(f"   Recall    : {m['recall']:.4f}")
    print(f"   F1 Score  : {m['f1']:.4f}")
    print(f"   CV Mean   : {m['cv_mean']:.4f} ± {m['cv_std']:.4f}")
    cm = m["confusion_matrix"]
    print(f"   Confusion Matrix:")
    print(f"       TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"       FN={cm[1][0]}  TP={cm[1][1]}")

print(f"\n✅ EDA complete — All plots saved to: {OUTPUT_DIR}/")
