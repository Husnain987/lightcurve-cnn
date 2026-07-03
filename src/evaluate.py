"""Evaluate the trained CNN on the held-out test set."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from model import LightCurveCNN

X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")
test_idx = np.load("data/processed/test_idx.npy")
index = pd.read_csv("data/processed/dataset_index.csv")

model = LightCurveCNN()
model.load_state_dict(torch.load("models/cnn_best.pt", weights_only=True))
model.eval()

X_test = torch.from_numpy(X[test_idx]).unsqueeze(1)
y_test = y[test_idx]

with torch.no_grad():
    logits = model(X_test).squeeze(1).numpy()
proba = 1 / (1 + np.exp(-logits))
pred = (proba >= 0.5).astype(int)

print(f"Test set: {len(y_test)} KOIs, {y_test.mean():.3f} confirmed\n")
print(classification_report(y_test, pred, target_names=["FALSE POSITIVE", "CONFIRMED"]))
print(f"Macro F1: {f1_score(y_test, pred, average='macro'):.3f}")
print(f"PR-AUC:  {average_precision_score(y_test, proba):.3f}")

cm = confusion_matrix(y_test, pred)
ConfusionMatrixDisplay(cm, display_labels=["FALSE POS", "CONFIRMED"]).plot(cmap="Blues")
plt.title("CNN confusion matrix (test set)")
plt.tight_layout()
plt.savefig("data/processed/confusion_matrix.png", dpi=150)

wrong = np.where(pred != y_test)[0]
n_show = min(6, len(wrong))
if n_show > 0:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, w in zip(axes.flat, wrong[:n_show]):
        row = index.iloc[test_idx[w]]
        ax.plot(X[test_idx[w]], lw=1)
        truth = "CONFIRMED" if y_test[w] else "FALSE POS"
        ax.set_title(f"{row.kepoi_name}: true {truth}, p={proba[w]:.2f}", fontsize=9)
    for ax in axes.flat[n_show:]:
        ax.axis("off")
    plt.suptitle("Misclassified light curves")
    plt.tight_layout()
    plt.savefig("data/processed/misclassified.png", dpi=150)
    print(f"\nSaved {n_show} misclassified examples to data/processed/misclassified.png")

print("Saved confusion matrix to data/processed/confusion_matrix.png")