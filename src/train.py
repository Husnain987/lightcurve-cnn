"""Train the LightCurveCNN with star-grouped splits and early stopping."""

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import LightCurveCNN

SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 10
LR = 1e-3

torch.manual_seed(SEED)
np.random.seed(SEED)


def make_loaders():
    X = np.load("data/processed/X.npy")
    y = np.load("data/processed/y.npy")
    groups = pd.read_csv("data/processed/dataset_index.csv")["kepid"].values

    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    trainval_idx, test_idx = next(outer.split(X, y, groups=groups))

    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, va = next(
        inner.split(X[trainval_idx], y[trainval_idx], groups=groups[trainval_idx])
    )
    train_idx, val_idx = trainval_idx[tr], trainval_idx[va]

    assert not set(groups[train_idx]) & set(groups[val_idx])
    assert not set(groups[train_idx]) & set(groups[test_idx])
    assert not set(groups[val_idx]) & set(groups[test_idx])

    def to_ds(idx):
        Xt = torch.from_numpy(X[idx]).unsqueeze(1)
        yt = torch.from_numpy(y[idx]).float().unsqueeze(1)
        return TensorDataset(Xt, yt)

    print(f"Split sizes: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    np.save("data/processed/test_idx.npy", test_idx)

    return (
        DataLoader(to_ds(train_idx), batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(to_ds(val_idx), batch_size=BATCH_SIZE),
        DataLoader(to_ds(test_idx), batch_size=BATCH_SIZE),
        y[train_idx],
    )


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            out = model(xb)
            loss = criterion(out, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(xb)
            n += len(xb)
    return total_loss / n


def main():
    train_loader, val_loader, test_loader, y_train = make_loaders()

    pos_frac = y_train.mean()
    pos_weight = torch.tensor([(1 - pos_frac) / pos_frac])
    print(f"Train positive fraction: {pos_frac:.3f}, pos_weight: {pos_weight.item():.2f}")

    model = LightCurveCNN()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val, since_best = float("inf"), 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer)
        val_loss = run_epoch(model, val_loader, criterion)
        marker = ""
        if val_loss < best_val:
            best_val, since_best = val_loss, 0
            torch.save(model.state_dict(), "models/cnn_best.pt")
            marker = " *"
        else:
            since_best += 1
        print(f"Epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f}{marker}")
        if since_best >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (best val {best_val:.4f})")
            break

    print("Best model saved to models/cnn_best.pt")


if __name__ == "__main__":
    main()