"""Build the full training dataset: global views + labels for all downloaded KOIs."""

from pathlib import Path

import numpy as np
import pandas as pd

from make_global_view import global_view

LC_DIR = Path("data/raw/lightcurves")
OUT_DIR = Path("data/processed")


def main():
    sample = pd.read_csv("data/raw/koi_sample.csv")
    manifest = pd.read_csv("data/raw/manifest.csv")
    ok_names = set(manifest.loc[manifest["status"] == "ok", "kepoi_name"])

    views, labels, kepids, names = [], [], [], []
    skipped = 0

    todo = sample[sample["kepoi_name"].isin(ok_names)]
    print(f"Processing {len(todo)} downloaded KOIs...")

    for i, row in enumerate(todo.itertuples(), 1):
        lc_path = LC_DIR / f"{row.kepoi_name}.csv"
        if not lc_path.exists():
            skipped += 1
            continue
        try:
            lc_df = pd.read_csv(lc_path).dropna()
            view = global_view(lc_df, row.koi_period, row.koi_time0bk)
        except Exception:
            view = None

        if view is None:
            skipped += 1
            continue

        views.append(view)
        labels.append(1 if row.koi_disposition == "CONFIRMED" else 0)
        kepids.append(row.kepid)
        names.append(row.kepoi_name)

        if i % 100 == 0:
            print(f"  [{i}/{len(todo)}] processed, {skipped} skipped")

    X = np.stack(views).astype(np.float32)
    y = np.array(labels, dtype=np.int64)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "X.npy", X)
    np.save(OUT_DIR / "y.npy", y)
    pd.DataFrame({"kepoi_name": names, "kepid": kepids, "label": y}).to_csv(
        OUT_DIR / "dataset_index.csv", index=False
    )

    print(f"\nDone. X: {X.shape}, y: {y.shape}")
    print(f"Skipped: {skipped}")
    print(f"Class balance: {y.mean():.3f} confirmed")
    print(f"Saved to {OUT_DIR}/X.npy, y.npy, dataset_index.csv")


if __name__ == "__main__":
    main()