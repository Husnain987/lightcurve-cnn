"""Prototype: flatten and phase-fold a single KOI's light curve."""

import lightkurve as lk
import matplotlib.pyplot as plt
import pandas as pd

KOI_NAME = "K00107.01"  # confirmed planet, from our first downloads

sample = pd.read_csv("data/raw/koi_sample.csv")
row = sample[sample["kepoi_name"] == KOI_NAME].iloc[0]
print(f"{KOI_NAME}: {row.koi_disposition}, period={row.koi_period:.3f} d")

lc_df = pd.read_csv(f"data/raw/lightcurves/{KOI_NAME}.csv").dropna()
lc = lk.LightCurve(time=lc_df["time"], flux=lc_df["flux"])

flat = lc.flatten(window_length=401)
folded = flat.fold(period=row.koi_period, epoch_time=row.koi_time0bk)

fig, axes = plt.subplots(3, 1, figsize=(10, 10))
lc.scatter(ax=axes[0], s=1)
axes[0].set_title("Raw stitched light curve")
flat.scatter(ax=axes[1], s=1)
axes[1].set_title("Flattened")
folded.scatter(ax=axes[2], s=1)
axes[2].set_title(f"Phase-folded (P={row.koi_period:.2f} d)")
plt.tight_layout()
plt.savefig("data/processed/fold_one_demo.png", dpi=150)
print("Saved plot to data/processed/fold_one_demo.png")