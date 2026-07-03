"""Baselines: dummy classifier and logistic regression on the global views."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

SEED = 42

X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")
index = pd.read_csv("data/processed/dataset_index.csv")

print(f"Dataset: X={X.shape}, y={y.shape}, {y.mean():.3f} confirmed")

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
train_idx, test_idx = next(splitter.split(X, y, groups=index["kepid"]))

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
print(f"Train: {len(X_train)}, Test: {len(X_test)}")
print(f"Star overlap: {set(index.loc[train_idx, 'kepid']) & set(index.loc[test_idx, 'kepid'])}")

results = {}

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
results["dummy"] = f1_score(y_test, dummy.predict(X_test), average="macro")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

logreg = LogisticRegression(max_iter=2000, random_state=SEED)
logreg.fit(X_train_s, y_train)
pred = logreg.predict(X_test_s)
proba = logreg.predict_proba(X_test_s)[:, 1]

results["logistic"] = f1_score(y_test, pred, average="macro")

print("\n--- Logistic regression report ---")
print(classification_report(y_test, pred, target_names=["FALSE POSITIVE", "CONFIRMED"]))
print(f"PR-AUC: {average_precision_score(y_test, proba):.3f}")

print("\n--- Macro F1 summary ---")
for name, score in results.items():
    print(f"{name:>10}: {score:.3f}")