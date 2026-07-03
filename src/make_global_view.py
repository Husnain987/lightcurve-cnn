"""Convert a folded light curve into a fixed-length binned 'global view'."""

import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_BINS = 201


def global_view(lc_df: pd.DataFrame, period: float, epoch: float) -> np.ndarray | None:
    """Flatten, fold, and bin one light curve into N_BINS points."""
    lc = lk.LightCurve(time=lc_df["time"], flux=lc_df["flux"])
    flat = lc.flatten(window_length=401)
    folded = flat.fold(period=period, epoch_time=epoch)

    phase = folded.time.value
    flux = folded.flux.value

    bins = np.linspace(phase.min(), phase.max(), N_BINS + 1)
    idx = np.digitize(phase, bins) - 1
    idx = np.clip(idx, 0, N_BINS - 1)

    view = np.full(N_BINS, np.nan)
    for b in range(N_BINS):
        in_bin = flux[idx == b]
        if len(in_bin) > 0:
            view[b] = np.median(in_bin)

    if np.isnan(view).sum() > N_BINS * 0.1:
        return None
    nan_mask = np.isnan(view)
    view[nan_mask] = np.interp(
        np.flatnonzero(nan_mask), np.flatnonzero(~nan_mask), view[~nan_mask]
    )

    view = view - np.median(view)
    depth = np.abs(view.min())
    if depth == 0:
        return None
    return view / depth


if __name__ == "__main__":
    KOI_NAME = "K00107.01"
    sample = pd.read_csv("data/raw/koi_sample.csv")
    row = sample[sample["kepoi_name"] == KOI_NAME].iloc[0]

    lc_df = pd.read_csv(f"data/raw/lightcurves/{KOI_NAME}.csv").dropna()
    view = global_view(lc_df, row.koi_period, row.koi_time0bk)

    print(f"Global view shape: {view.shape}")
    print(f"Min: {view.min():.3f}, Max: {view.max():.3f}")

    plt.figure(figsize=(10, 4))
    plt.plot(view, ".-")
    plt.title(f"{KOI_NAME} global view ({N_BINS} bins)")
    plt.xlabel("Bin")
    plt.ylabel("Normalized flux")
    plt.tight_layout()
    plt.savefig("data/processed/global_view_demo.png", dpi=150)
    print("Saved plot to data/processed/global_view_demo.png")