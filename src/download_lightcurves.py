"""Download Kepler light curves from MAST for the sampled KOIs. Resumable."""

from pathlib import Path

import lightkurve as lk
import pandas as pd

SAMPLE_PATH = Path("data/raw/koi_sample.csv")
LC_DIR = Path("data/raw/lightcurves")
MANIFEST_PATH = Path("data/raw/manifest.csv")


def download_one(kepid: int) -> pd.DataFrame | None:
    """Download all long-cadence quarters for one star, stitched into one series."""
    search = lk.search_lightcurve(f"KIC {kepid}", author="Kepler", cadence="long")
    if len(search) == 0:
        return None
    lc = search.download_all().stitch()
    return pd.DataFrame({"time": lc.time.value, "flux": lc.flux.value})


def main():
    LC_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(SAMPLE_PATH)

    if MANIFEST_PATH.exists():
        manifest = pd.read_csv(MANIFEST_PATH)
        done = set(manifest["kepoi_name"])
        print(f"Resuming: {len(done)} KOIs already attempted")
    else:
        manifest = pd.DataFrame(columns=["kepoi_name", "kepid", "status", "n_points"])
        done = set()

    todo = sample[~sample["kepoi_name"].isin(done)].sample(frac=1, random_state=0)
    print(f"To download: {len(todo)} KOIs")

    for i, row in enumerate(todo.itertuples(), 1): 
        out_path = LC_DIR / f"{row.kepoi_name}.csv"
        try:
            lc_df = download_one(row.kepid)
            if lc_df is None or len(lc_df) == 0:
                status, n_points = "no_data", 0
            else:
                lc_df.to_csv(out_path, index=False)
                status, n_points = "ok", len(lc_df)
        except Exception as e:
            status, n_points = f"error: {type(e).__name__}", 0

        manifest.loc[len(manifest)] = [row.kepoi_name, row.kepid, status, n_points]
        manifest.to_csv(MANIFEST_PATH, index=False)

        print(f"[{i}/{len(todo)}] {row.kepoi_name}: {status}")


if __name__ == "__main__":
    main()